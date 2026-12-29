// The synthetic debugger: records a text, goes back, changes a value and runs the rest again.
// Disk and CPU only; the model file is only read.
//
// dq_debug MODEL.gguf TOKENS.txt [--mode decode|fast|float32] [--take N] [--every N]
//          [--touch TOUCH]... [--write N] [--stop RULE]... [--any-shape]
//   TOUCH      WORD[-LAST]:LAYER:PLACE[@FIRST[+COUNT]]:off | scale=X | add=X | set=X
//              PLACE: entry memory start block head middle experts expert shared end
//   --write N  after the text the model writes N words of its own, in both runs
//   --stop     margin=X | expert=LAYER,ID | winner: the first word where it happens
//   --every N  one state to go back to every N words (16)
//
// Lines: {"event":"word"} for each word run again, {"event":"stop"} for each rule,
//        {"event":"debug"} last, {"event":"error"} and exit code 1 when anything fails

#include <cstdlib>
#include <cstring>

#include "../src/Find.h"

static bool ReadNumber(const std::string& text, double& value)
{
	char* end = nullptr;
	value = strtod(text.c_str(), &end);
	return !text.empty() && *end == 0 && std::isfinite(value);
}

static bool ReadCount(const std::string& text, uint32_t& value)
{
	if (text.empty() || text.size() > 9 || text.find_first_not_of("0123456789") != std::string::npos)
		return false;
	value = (uint32_t)atol(text.c_str());
	return true;
}

static bool ReadTouch(const std::string& text, Touch& touch)
{
	std::vector<std::string> parts(1);
	for (char letter : text)
		if (letter == ':')
			parts.emplace_back();
		else
			parts.back() += letter;
	if (parts.size() != 4)
		return false;
	size_t dash = parts[0].find('-'), at = parts[2].find('@');
	uint32_t last = 0, first = 0, count = 0;
	if (!ReadCount(parts[0].substr(0, dash), touch.from) || !ReadCount(parts[1], touch.layer))
		return false;
	last = touch.from;
	if (dash != std::string::npos && !ReadCount(parts[0].substr(dash + 1), last))
		return false;
	touch.to = last + 1;
	std::string place = parts[2].substr(0, at);
	int found = -1;
	for (int i = 0; i < TOUCH_PLACES; i++)
		if (place == TOUCH_NAMES[i])
			found = i;
	if (found < 0)
		return false;
	touch.place = (TouchPlace)found;
	if (at != std::string::npos)
	{
		std::string stretch = parts[2].substr(at + 1);
		size_t plus = stretch.find('+');
		if (!ReadCount(stretch.substr(0, plus), first) || (plus != std::string::npos && (!ReadCount(stretch.substr(plus + 1), count) || count == 0)))
			return false;
		touch.first = first;
		touch.count = plus == std::string::npos ? 1 : count;
	}
	else if (touch.place == TOUCH_HEAD || touch.place == TOUCH_EXPERT)
		return false; // Which one?
	if (parts[3] == "off")
		return true;
	size_t equal = parts[3].find('=');
	std::string kind = parts[3].substr(0, equal);
	touch.kind = kind == "add" ? TOUCH_ADD : kind == "set" ? TOUCH_SET : TOUCH_SCALE;
	return equal != std::string::npos && (kind == "scale" || kind == "add" || kind == "set") && ReadNumber(parts[3].substr(equal + 1), touch.amount);
}

static bool ReadRule(const std::string& text, FindRule& rule)
{
	if (text == "winner")
	{
		rule.kind = FIND_WINNER;
		return true;
	}
	if (text.rfind("margin=", 0) == 0)
		return ReadNumber(text.substr(7), rule.margin);
	size_t comma = text.find(',');
	rule.kind = FIND_EXPERT;
	return text.rfind("expert=", 0) == 0 && comma != std::string::npos && ReadCount(text.substr(7, comma - 7), rule.layer) && ReadCount(text.substr(comma + 1), rule.expert);
}

static uint64_t GetTapeBytes(const Tape& tape)
{
	uint64_t values = 0;
	for (const TapeWord& word : tape.words)
		values += word.step.values.size() + word.residual.size();
	for (const TapeStop& stop : tape.stops)
	{
		values += stop.pleHistory.size();
		for (const LinearState& state : stop.linear)
			values += state.conv.size() + state.memory.size();
	}
	return values * sizeof(float);
}

int main(int argc, char** argv)
{
	std::vector<std::string> plain, rules;
	std::vector<Touch> touches;
	std::string mode = "decode", error;
	bool anyShape = false;
	uint32_t take = 0, every = 16, write = 0;
	for (int i = 1; i < argc; i++)
	{
		std::string name = argv[i], value = i + 1 < argc ? argv[i + 1] : "";
		bool ok = true;
		if (name == "--any-shape")
		{
			anyShape = true;
			continue;
		}
		if (name.rfind("--", 0) != 0)
		{
			plain.push_back(name);
			continue;
		}
		i++;
		if (name == "--mode")
			mode = value;
		else if (name == "--take")
			ok = ReadCount(value, take);
		else if (name == "--every")
			ok = ReadCount(value, every) && every > 0;
		else if (name == "--write")
			ok = ReadCount(value, write);
		else if (name == "--stop")
			rules.push_back(value);
		else if (name == "--touch")
		{
			touches.emplace_back();
			ok = ReadTouch(value, touches.back());
		}
		else
			ok = false;
		if (!ok)
			return PrintError("cannot read " + name + " " + value);
	}
	if (plain.size() != 2 || (mode != "decode" && mode != "fast" && mode != "float32"))
		return PrintError("usage: dq_debug MODEL.gguf TOKENS.txt [--mode decode|fast|float32] [--take N] [--every N] [--touch TOUCH]... [--write N] [--stop RULE]...");
	std::vector<FindRule> stops(rules.size());
	for (size_t i = 0; i < rules.size(); i++)
		if (!ReadRule(rules[i], stops[i]))
			return PrintError("cannot read --stop " + rules[i]);
#ifndef DQ_FAST_MATVEC
	if (mode == "fast")
		return PrintError("this program was built without the fast mode");
#endif
	g_fastMatVec = mode == "fast";

	std::vector<int32_t> tokens;
	Model model;
	if (!ReadTokens(plain[1], tokens, error) || !OpenModel(plain[0], anyShape, model, error))
		return PrintError(error);
	if (take > 0 && take < tokens.size())
		tokens.resize(take);
	uint32_t count = (uint32_t)tokens.size(), layers = model.config.layers;

	Tape tape;
	auto start = std::chrono::steady_clock::now();
	StartTape(tape, model, mode == "float32" ? STORAGE_FLOAT32 : STORAGE_DECODE, count + write, every);
	for (uint32_t t = 0; t < count + write; t++)
		if (!RecordWord(tape, t < count ? tokens[t] : (int32_t)tape.words.back().winner, nullptr, error))
			return PrintError(error);
	double recorded = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), redone = 0;

	Rerun again;
	int partWord = -1, partLayer = -1;
	std::string partPlace;
	if (!touches.empty())
	{
		start = std::chrono::steady_clock::now();
		if (!RunAgain(tape, touches, count, write, again, error))
			return PrintError(error);
		redone = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		for (size_t k = 0; k < again.words.size(); k++)
		{
			const TapeWord &was = tape.words[again.from + k], &now = again.words[k];
			Parting parting = FindParting(was.step, now.step);
			if (parting.found && partWord < 0)
			{
				partWord = (int)(again.from + k);
				partLayer = parting.layer;
				partPlace = parting.place;
			}
			std::vector<float> before, after;
			GetScores(tape.run, was.residual, before);
			GetScores(again.run, now.residual, after);
			std::vector<double> gaps = GetLayerGaps(was.step, now.step, layers);
			PrintLine("{\"event\":\"word\",\"word\":" + std::to_string(again.from + k) + ",\"token\":[" + std::to_string(was.token) + "," + std::to_string(now.token) + "],\"winner\":[" + std::to_string(was.winner) + "," + std::to_string(now.winner)
				+ "],\"margin\":[" + WriteReal(was.margin) + "," + WriteReal(now.margin) + "],\"divergence\":" + WriteReal(GetDivergence(before, after), 6) + ",\"layer_gaps\":" + WriteReals(gaps.data(), gaps.size(), 4) + "}");
		}
	}
	const std::vector<TapeWord>& watched = touches.empty() ? tape.words : again.words;
	uint32_t from = touches.empty() ? 0 : again.from;
	for (size_t i = 0; i < stops.size(); i++)
	{
		int at = FindWord(watched, tape.words.data() + from, tape.words.size() - from, stops[i]);
		PrintLine("{\"event\":\"stop\",\"rule\":\"" + EscapeJson(rules[i]) + "\",\"word\":" + std::to_string(at < 0 ? -1 : at + (int)from) + "}");
	}
	PrintLine("{\"event\":\"debug\",\"words\":" + std::to_string(count) + ",\"written\":" + std::to_string(write) + ",\"parted\":" + (partWord < 0 ? "null" : "[" + std::to_string(partWord) + "," + std::to_string(partLayer) + ",\"" + partPlace + "\"]")
		+ ",\"absent\":" + std::to_string(again.absent) + ",\"stops\":" + std::to_string(tape.stops.size()) + ",\"tape_mb\":" + WriteReal((double)GetTapeBytes(tape) / 1e6, 4) + ",\"record_seconds\":" + WriteReal(recorded, 4) + ",\"again_seconds\":" + WriteReal(redone, 4) + ",\"mode\":\"" + mode + "\"}");
	CloseModel(model);
	return 0;
}
