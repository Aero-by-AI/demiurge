// The Demiurge kept open for a conversation. One question per line on stdin, one JSON object per line on stdout.
//
// dq_chat MODEL.gguf CONTEXT [--any-shape] [--plugs FILE]
//   ask GENERATE STOP ID ID ...   the whole conversation in tokens. What was already read is not read again.
//   plug PLUG                     changes the strength of a piece from the next word on (PlugList.h). 1 takes the plug away.
//   unplug                        all of them. The next question is read again from the start.
//   plugs                         tells what is plugged.
//   pulse FILE                    puts in the circuits of a compiled file of Pulse (PulseChat.h). The conversation goes on.
//   unpulse [NAME]                takes that one out, or all of them: the weights are again those of the file. What was read stays as it was read.
//   circuits                      tells what is in.
//                                 A memory does not go in this way: it fires once, by `fire`.
//   route                         how many of the tokens held have what a route is made of.
//   sleep FILE [SEGMENT [inner]]  writes the route that makes the model say again all it holds (Route.h). SEGMENT 0: the default.
//                                 inner: the file also keeps what `wake FILE inner` needs.
//                                 missed_steps: [step, token run, token wanted next, best other token, gap], 32 at most.
//                                 carried: how many of those the file keeps as they are: all, or it is an error when they are too many.
//   wake FILE [nowire|shuffled]   on an engine that holds nothing: says it all to itself, with no output, and holds it. The two words are controls.
//   wake FILE inner [nowire|shuffled]   the same, faster: the last layer alone finds all the tokens, then they are read in one block.
//                                 The controls only tell if the hash came out the same, and read nothing.
//   probe KIND FOLD START FROM ID ID ...   a question about what is held, with its answer, for `compact` (Inject.h). KIND: fit, guard, check, leak.
//   probes clear                  forgets them. The probes are never written.
//   probes score I I ...          mean of log p, by the conversation held now, of the words of these answers.
//   aside, aside end              the conversation moves away as it is and the engine is empty, to write questions about it; then it is back.
//   compact FILE [rank=16] [first=19] [places=attn,ssm,shared] [target=state|heads] [cross=1] [weights=kl|flat] [ridge=0] [guard=1]
//                                 what is held becomes a small change of the weights, in FILE. What is held stays.
//   inject FILE [dose=1] [draw=SEED] [zero=1]   leaves what is held and starts empty, with that change on. draw, zero: controls.
//   eject                         takes the change away and starts empty.
//   kindle FILE [slots=32] [symbol=ID] [steps=15] [turns=12] [recipe=FILE]   what is held becomes a circuit that fires once (FireOnce.h). What is held stays.
//                                 recipe: a compiled memory of Pulse, for the name and the slots. The circuits that are in go out for the solve and come back.
//   fire FILE [draw=SEED] [zero=1]   starts empty: circuit in, its symbols once with no output, circuit out. `held` then has only the symbols.
//   add FILE                      fires beside what is held: its symbols come after it, and the conversation goes on. Only what they left in the attention comes;
//                                 the linear memories stay as they were. `at`: where its symbols begin.
//   ssm keep, ssm put             keeps a copy of the linear memories; puts it in the place of the ones of now. What the attention holds stays.
//   between ID ID ...             what `fire` will always be followed by (the system turn): `kindle` solves each question after it. Alone: nothing.
//   weights                       a hash of the matrices a circuit can change.
//   measure ID ID ...             a text read from empty, without and with all that is in (change, plugs, circuits): how far the scores move.
//                                 With a circuit that has rules it is refused. `nudge ID ...`: one last bit instead.
//   mark, back                    keeps the place of the conversation; comes back to it, with no word read again.
//   held                          the tokens held.
//   state                         a hash of the whole state.
//   ROUTE_GB                      memory for what a route is made of, 1 GB if not set; past it, it is dropped and `route` says so. 0: none.
//   SIGUSR1                       stops the answer after the token being made.

#include <atomic>
#include <csignal>
#include <cstring>
#include <iostream>
#include <sstream>

#include "../../direct_query/src/FireOnce.h"
#include "../../direct_query/src/Inject.h"
#include "../../direct_query/src/Lines.h"
#include "../../direct_query/src/PlugList.h"
#include "../../direct_query/src/Predict.h"
#include "../../direct_query/src/Route.h"
#include "../src/PulseMemory.h"

static std::atomic<bool> g_stop{ false };

struct StopAnswer
{
};

inline std::string WriteIds(const std::vector<int32_t>& tokens, size_t first)
{
	std::string out;
	for (size_t i = first; i < tokens.size(); i++)
		out += (out.empty() ? "" : ",") + std::to_string(tokens[i]);
	return out;
}

inline bool ParseInjectOption(const std::string& text, InjectOptions& options)
{
	size_t at = text.find('=');
	std::string name = text.substr(0, at), value = at == std::string::npos ? "" : text.substr(at + 1);
	if (value.empty())
		return false;
	if (name == "rank")
		return (options.rank = (uint32_t)atoi(value.c_str())) > 0;
	if (name == "first")
		options.first = (uint32_t)atoi(value.c_str());
	else if (name == "cross")
		options.cross = value != "0";
	else if (name == "ridge")
		options.ridge = atof(value.c_str());
	else if (name == "guard")
		options.guard = atof(value.c_str());
	else if (name == "target" && (value == "state" || value == "heads"))
		options.state = value == "state";
	else if (name == "weights" && (value == "kl" || value == "flat"))
		options.byKl = value == "kl";
	else if (name == "places")
	{
		std::istringstream list(value);
		std::fill_n(options.kinds, (size_t)INJECT_KINDS, false);
		for (std::string word; std::getline(list, word, ',');)
		{
			size_t kind = std::find(INJECT_NAMES, INJECT_NAMES + INJECT_KINDS, word) - INJECT_NAMES;
			if (kind == INJECT_KINDS)
				return false;
			options.kinds[kind] = true;
		}
	}
	else
		return false;
	return true;
}

int main(int argc, char** argv)
{
	if (argc < 3)
		return PrintError("usage: dq_chat MODEL.gguf CONTEXT");
	signal(SIGUSR1, [](int) { g_stop = true; });
	std::string error;
	Model model;
	uint32_t context = (uint32_t)std::max(16, atoi(argv[2]));
	bool anyShape = false;
	std::string plugFile;
	for (int i = 3; i < argc; i++)
		if (std::string(argv[i]) == "--any-shape")
			anyShape = true;
		else if (std::string(argv[i]) == "--plugs" && i + 1 < argc)
			plugFile = argv[++i];
	if (!OpenModel(argv[1], anyShape, model, error))
		return PrintError(error);
	Sockets sockets;
	if (!plugFile.empty() && !ReadPlugFile(model.config, plugFile, sockets.plugs, error))
		return PrintError(error);
	const char* cacheText = getenv("CACHE_GB");
	double cacheGb = cacheText ? atof(cacheText) : 3.4;
	if (cacheGb > 0)
		g_streamFrom = 1; // The question comes straight from the disk.
	// The answer: the experts used most stay in 3.4 GB of our own, the next ones are read ahead of their router.
	// The best of what was measured on the notebook with 7.6 GB for Linux; CACHE_GB=0 leaves all to the memory of the system, best where the model fits in it.
	ExpertCache& cache = GetExpertCache();
	cache.guesses = 8;
	cache.learn = 0.2f;
	if (cacheGb > 0 && !OpenExpertCache(model, (uint64_t)(cacheGb * 1e9), 4))
		std::cerr << "the experts are left to the memory of the system" << std::endl;
	if (cacheGb > 0 && !getenv("NO_HOLD"))
		std::cerr << "weights of every token held in memory: " << HoldSharedWeights(model) / 1000000 << " MB" << std::endl;
	RunState run;
	StartRun(run, model, STORAGE_DECODE, context);
	Pulse::ChatCircuits circuits;
	circuits.live.model = &model;
	run.sockets = &circuits.sockets; // Made again for each answer: the plugs of the chat and those of the circuits.
	std::vector<int32_t> held; // The tokens `run` has read.
	RouteRows rows;            // Of the tokens held, or empty.
	const char* routeText = getenv("ROUTE_GB");
	double routeBytes = (routeText ? atof(routeText) : 1) * 1e9;
	bool collecting = false;
	Pulse::Live& live = circuits.live; // One for the model: the circuits that stay, by name, and the ones of `inject`, which have none in `circuits.names`.
	std::vector<InjectProbe> probes;
	InjectMark mark;
	std::vector<int32_t> marked;
	FireAside aside;
	std::vector<int32_t> between;
	std::vector<LinearState> keptLinear; // Of `ssm keep`.
	auto collect = [&](BlockWork& work, uint32_t layer)
	{
		if (!collecting)
			return;
		CollectRows(rows, work, layer);
		if (CountRouteBytes(rows) <= routeBytes)
			return;
		rows = RouteRows{};
		collecting = false;
	};
	auto matchRows = [&] // Rows that are not of all the tokens held are of no use.
	{
		if (rows.count != held.size())
			rows = RouteRows{};
		else
			rows.tokens = held;
	};
	auto forget = [&]
	{
		ResetState(run);
		held.clear();
		rows = RouteRows{};
		mark = InjectMark{};
	};
	auto writeHash = [](uint64_t hash)
	{
		char text[20];
		snprintf(text, sizeof(text), "%016llx", (unsigned long long)hash);
		return std::string(text);
	};
	auto tellPlugs = [&]
	{
		std::string list;
		for (const Plug& plug : sockets.plugs)
			list += (list.empty() ? "\"" : ",\"") + WritePlug(plug) + "\"";
		PrintLine("{\"event\":\"plugs\",\"plugs\":[" + list + "],\"touched\":" + (run.touched ? "true" : "false") + "}");
	};
	auto tellCircuits = [&]
	{
		std::string list;
		for (const std::string& name : circuits.names)
		{
			Pulse::Circuit circuit;
			size_t rules = 0;
			for (const Pulse::Circuit& each : circuits.live.circuits)
				if (each.name == name)
					circuit = each;
			for (const Pulse::RuledCircuit& each : circuits.rules.circuits)
				if (each.circuit.name == name)
					rules = each.rules.list.size();
			list += std::string(list.empty() ? "" : ",") + "{\"name\":\"" + EscapeJson(name) + "\",\"weights\":" + std::to_string(circuit.distortions.size()) + ",\"always\":" + std::to_string(circuit.always.size()) + ",\"last_word\":" + std::to_string(Pulse::ListActions(circuit).size()) + ",\"rules\":" + std::to_string(rules) + "}";
		}
		PrintLine("{\"event\":\"circuits\",\"circuits\":[" + list + "],\"matrices\":" + std::to_string(circuits.live.changed.size()) + "}");
	};
	auto hasNameless = [&] { return std::any_of(live.circuits.begin(), live.circuits.end(), [&](const Pulse::Circuit& each) { return std::find(circuits.names.begin(), circuits.names.end(), each.name) == circuits.names.end(); }); };
	PrintLine("{\"event\":\"ready\",\"context\":" + std::to_string(context) + "}");

	for (std::string text; std::getline(std::cin, text);)
	{
		std::istringstream words(text);
		std::string order;
		PredictOptions options;
		int32_t stop = -1;
		std::vector<int32_t> tokens;
		words >> order;
		circuits.sockets = sockets; // Not what the last answer left there.
		if (order == "plug")
		{
			Plug plug;
			std::string rest;
			std::getline(words, rest);
			if (!ParsePlug(model.config, rest, plug, error))
			{
				PrintError(error);
				continue;
			}
			std::erase_if(sockets.plugs, [&](const Plug& old) { return old.kind == plug.kind && old.layer == plug.layer && old.index == plug.index; });
			if (plug.scale != 1)
				sockets.plugs.push_back(plug);
		}
		if (order == "unplug")
		{
			sockets.plugs.clear();
			if (run.touched)
				forget();
		}
		if (order == "plug" || order == "unplug" || order == "plugs")
		{
			tellPlugs();
			continue;
		}
		if (order == "pulse" || order == "unpulse" || order == "circuits")
		{
			std::string rest;
			std::getline(words >> std::ws, rest);
			error.clear();
			if (order == "pulse" && Pulse::IsMemoryFile(rest))
				PrintError(rest + " is a memory: it does not stay in, it fires once, by `fire`");
			else if ((order == "pulse" && !Pulse::InjectFile(circuits, rest, error)) || (order == "unpulse" && !Pulse::EjectNamed(circuits, rest, error)))
				PrintError(error);
			else
				tellCircuits();
			continue;
		}
		bool clean = sockets.plugs.empty() && !run.touched && live.circuits.empty() && circuits.names.empty();
		if (order == "route")
		{
			PrintLine("{\"event\":\"route\",\"steps\":" + std::to_string(rows.count) + ",\"good\":" + (clean && rows.count && rows.count == held.size() ? "true" : "false") + "}");
			continue;
		}
		if (order == "held")
		{
			PrintLine("{\"event\":\"held\",\"ids\":[" + WriteIds(held, 0) + "]}");
			continue;
		}
		if (order == "state")
		{
			PrintLine("{\"event\":\"state\",\"hash\":\"" + writeHash(HashState(run)) + "\",\"position\":" + std::to_string(run.position) + "}");
			continue;
		}
		if (order == "mark" || order == "back")
		{
			if (order == "mark")
			{
				SetMark(run, mark);
				marked = held;
			}
			else if (!mark.set)
			{
				PrintError("no mark");
				continue;
			}
			else
			{
				ReturnToMark(run, mark);
				held = marked;
				rows = RouteRows{};
			}
			PrintLine("{\"event\":\"" + order + "\",\"held\":" + std::to_string(held.size()) + "}");
			continue;
		}
		if (order == "probe")
		{
			InjectProbe probe;
			std::string kind;
			words >> kind >> probe.fold >> probe.start >> probe.from;
			for (int32_t token; words >> token;)
				probe.tokens.push_back(token);
			size_t which = std::find(PROBE_NAMES, PROBE_NAMES + PROBE_KINDS, kind) - PROBE_NAMES;
			bool good = which < PROBE_KINDS && probe.start <= probe.from && (size_t)probe.from + 2 <= probe.tokens.size();
			for (int32_t token : probe.tokens)
				good = good && token >= 0 && (uint32_t)token < model.config.vocab;
			probe.kind = (ProbeKind)which;
			if (good)
				probes.push_back(probe);
			if (good)
				PrintLine("{\"event\":\"probe\",\"count\":" + std::to_string(probes.size()) + "}");
			else
				PrintError("not a probe");
			continue;
		}
		if (order == "between")
		{
			between.clear();
			for (int32_t token; words >> token;)
				if (token >= 0 && (uint32_t)token < model.config.vocab)
					between.push_back(token);
			PrintLine("{\"event\":\"between\",\"count\":" + std::to_string(between.size()) + "}");
			continue;
		}
		if (order == "aside")
		{
			bool end = (bool)(words >> order);
			if (end != aside.set || hasNameless())
			{
				PrintError(hasNameless() ? "a circuit is in" : end ? "nothing is aside" : "something is aside already");
				continue;
			}
			if (end)
				EndAside(run, held, rows, aside);
			else
				SetAside(run, held, rows, aside);
			mark = InjectMark{};
			PrintLine("{\"event\":\"aside\",\"held\":" + std::to_string(held.size()) + "}");
			continue;
		}
		if (order == "probes")
		{
			std::vector<uint32_t> which;
			std::vector<double> scores;
			if (words >> order && order == "score")
			{
				double begin = GetSeconds();
				for (uint32_t probe; words >> probe;)
					which.push_back(probe);
				if (held.empty() || which.empty() || !ScoreAnswers(run, probes, which, scores, error))
				{
					PrintError(held.empty() || which.empty() ? "nothing is held, or no probe was named" : error);
					continue;
				}
				std::string list;
				for (double score : scores)
					list += (list.empty() ? "" : ",") + WriteReal(score, 5);
				PrintLine("{\"event\":\"probes\",\"count\":" + std::to_string(probes.size()) + ",\"scores\":[" + list + "],\"seconds\":" + WriteReal(GetSeconds() - begin, 5) + "}");
				continue;
			}
			probes.clear();
			PrintLine("{\"event\":\"probes\",\"count\":0}");
			continue;
		}
		if (order == "compact")
		{
			double begin = GetSeconds();
			std::string file;
			InjectOptions how;
			InjectReport report;
			Inject made;
			uint64_t bytes = 0;
			words >> file;
			bool good = !file.empty();
			for (std::string word; words >> word;)
				good = good && ParseInjectOption(word, how);
			if (!good)
				PrintError("bad option for compact");
			else if (!sockets.plugs.empty() || !live.circuits.empty() || !circuits.names.empty())
				PrintError("something is plugged, or a circuit is in");
			else if (held.empty() || probes.empty())
				PrintError(held.empty() ? "nothing is held" : "no probes");
			else if (!MakeInject(run, nullptr, probes, how, made, report, error) || !WriteMemory(file, GetCircuit(made, "memory"), "stays", bytes, error))
				PrintError(error);
			else
			{
				std::string list;
				for (const InjectSolve& solve : report.solves)
					list += std::string(list.empty() ? "" : ",") + "{\"layer\":" + std::to_string(solve.layer) + ",\"piece\":\"" + INJECT_NAMES[solve.kind] + "\",\"rows\":" + std::to_string(solve.rows) + ",\"ridge\":" + WriteReal(solve.ridge, 3) + ",\"left_out\":" + WriteReal(solve.left, 4) + ",\"fit\":" + WriteReal(solve.fit, 4) + ",\"check\":" + WriteReal(solve.check, 4) + ",\"push\":" + WriteReal(solve.push, 4) + ",\"cut\":" + WriteReal(solve.cut, 3) + "}";
				PrintLine("{\"event\":\"compact\",\"held\":" + std::to_string(held.size()) + ",\"rank\":" + std::to_string(how.rank) + ",\"places\":" + std::to_string(made.places.size()) + ",\"bytes\":" + std::to_string(bytes) + ",\"bytes_16\":" + std::to_string(CountHalfBytes(GetCircuit(made, "memory"))) + ",\"seconds\":" + WriteReal(GetSeconds() - begin, 5) + ",\"kl_empty\":" + WriteReal(report.klPlain, 5) + ",\"kl_circuit\":" + WriteReal(report.klNow, 5) + ",\"right_context\":" + WriteReal(report.rightTruth, 4) + ",\"right_empty\":" + WriteReal(report.rightPlain, 4) + ",\"right_circuit\":" + WriteReal(report.rightNow, 4) + ",\"kl_unrelated\":" + WriteReal(report.moved, 5) + ",\"solves\":[" + list + "]}");
			}
			continue;
		}
		if (order == "inject")
		{
			double begin = GetSeconds();
			std::string file;
			Pulse::Circuit read;
			double dose = 1;
			int64_t seed = -1;
			bool zero = false;
			words >> file;
			bool good = !file.empty();
			for (std::string word; words >> word;)
				if (word.rfind("dose=", 0) == 0)
					dose = atof(word.c_str() + 5);
				else if (word.rfind("draw=", 0) == 0)
					seed = atoll(word.c_str() + 5);
				else if (word == "zero=1")
					zero = true;
				else
					good = false;
			if (!good)
				PrintError("usage: inject FILE [dose=1] [draw=SEED] [zero=1]");
			else if (!circuits.names.empty())
				PrintError("take the other circuits out first");
			else if (std::string note; !ReadMemory(file, read, note, error) || note != "stays")
				PrintError(error.empty() ? file + " fires once: use `fire`" : error);
			else
			{
				if (seed >= 0)
					DrawDirections(read, (uint32_t)seed);
				for (Pulse::Distortion& d : read.distortions)
				{
					d.strength *= (float)dose;
					if (zero) // Control: the matrices change to 32 bits, and nothing is added.
						std::fill(d.up.begin(), d.up.end(), 0.0f);
				}
				std::vector<Pulse::Circuit> before = live.circuits;
				live.circuits.clear();
				if (!Pulse::InjectCircuit(live, read, error))
				{
					live.circuits = before;
					Pulse::RefreshLive(live);
					PrintError(error);
					continue;
				}
				size_t freed = held.size();
				forget();
				PrintLine("{\"event\":\"inject\",\"places\":" + std::to_string(read.distortions.size()) + ",\"freed\":" + std::to_string(freed) + ",\"position\":" + std::to_string(run.position) + ",\"seconds\":" + WriteReal(GetSeconds() - begin, 5) + "}");
			}
			continue;
		}
		if (order == "kindle")
		{
			double begin = GetSeconds();
			std::string file;
			FireOptions how;
			FireReport report;
			Pulse::Circuit made = Pulse::MakeCircuit("memory");
			RunState empty;
			uint64_t bytes = 0;
			std::string why;
			bool good = (bool)(words >> file);
			for (std::string word; words >> word;)
			{
				size_t at = word.find('=');
				std::string name = word.substr(0, at);
				int value = at == std::string::npos ? -1 : atoi(word.c_str() + at + 1);
				if (name == "recipe" && at != std::string::npos)
				{
					Pulse::Recipe recipe;
					std::string path = word.substr(at + 1);
					if (!Pulse::ReadRecipe(path, recipe, why) || !recipe.slots)
						why = why.empty() ? path + " has no memory to make" : why;
					else
						made = Pulse::MakeCircuit(recipe.name), how.slots = recipe.slots;
				}
				else if (value < 0)
					good = false;
				else if (name == "slots")
					how.slots = (uint32_t)value;
				else if (name == "symbol")
					how.symbol = value;
				else if (name == "steps")
					how.steps = (uint32_t)value;
				else if (name == "turns")
					how.turns = (uint32_t)value;
				else
					good = false;
			}
			if (!good)
				PrintError("usage: kindle FILE [slots=32] [symbol=ID] [steps=15] [turns=12] [recipe=FILE]");
			else if (!why.empty())
				PrintError(why);
			else if (!sockets.plugs.empty() || hasNameless())
				PrintError("something is plugged, or a circuit is in");
			else if (held.empty() || probes.empty())
				PrintError(held.empty() ? "nothing is held" : "no probes");
			else
			{
				StartRun(empty, model, STORAGE_DECODE, context);
				how.between = between;
				if (!Pulse::RunAlone(circuits, sockets, error, [&] { return KindleCircuit(live, empty, how, run, probes, made, report, error); }) || !WriteMemory(file, made, "fires " + std::to_string(how.slots) + " " + std::to_string(how.symbol), bytes, error))
				{
					PrintError(error);
					continue;
				}
				std::string list;
				for (const FireReport::Layer& layer : report.layers)
					list += std::string(list.empty() ? "" : ",") + "[" + std::to_string(layer.layer) + "," + WriteReal(layer.start, 3) + "," + WriteReal(layer.fit, 3) + "," + WriteReal(layer.check, 3) + "," + WriteReal(layer.push, 3) + "]";
				PrintLine("{\"event\":\"kindle\",\"held\":" + std::to_string(held.size()) + ",\"slots\":" + std::to_string(how.slots) + ",\"bytes\":" + std::to_string(bytes) + ",\"bytes_16\":" + std::to_string(CountHalfBytes(made)) + ",\"seconds\":" + WriteReal(GetSeconds() - begin, 5) + ",\"layers\":[" + list + "],\"left\":\"" + writeHash(HashState(empty)) + "\"}");
			}
			continue;
		}
		if (order == "ssm")
		{
			std::string what;
			words >> what;
			if (held.empty() || hasNameless() || (what != "keep" && (what != "put" || keptLinear.empty())))
			{
				PrintError("usage: ssm keep, then ssm put, with something held and no change of `inject` in");
				continue;
			}
			if (what == "keep")
				keptLinear = run.linear;
			else
			{
				run.linear = keptLinear;
				rows = RouteRows{};
			}
			PrintLine("{\"event\":\"ssm\",\"held\":" + std::to_string(held.size()) + "}");
			continue;
		}
		if (order == "fire" || order == "add")
		{
			double begin = GetSeconds();
			std::string file, note, kind;
			Pulse::Circuit read;
			FireOptions how;
			RunState empty;
			int64_t seed = -1;
			bool joins = order == "add", whole = !held.empty() && !aside.set, zero = false, good = (bool)(words >> file);
			for (std::string word; words >> word;)
				if (word.rfind("draw=", 0) == 0)
					seed = atoll(word.c_str() + 5);
				else if (word == "zero=1")
					zero = true;
				else
					good = false;
			if (!good || !sockets.plugs.empty() || hasNameless())
			{
				PrintError(good ? "something is plugged, or a circuit is in" : "usage: " + order + " FILE [draw=SEED] [zero=1]");
				continue;
			}
			for (uint32_t i = 0; i < model.config.layers; i++) // Places in files, or hidden, are not joined.
				whole = whole && (model.layers[i].linear || (run.attention[i].past.empty() && run.attention[i].indexFrom == 0 && run.attention[i].seenFrom == 0));
			if (joins && !whole)
			{
				PrintError("nothing is held to add to");
				continue;
			}
			if (!ReadMemory(file, read, note, error))
			{
				PrintError(error);
				continue;
			}
			std::istringstream numbers(note);
			if (!(numbers >> kind >> how.slots >> how.symbol) || kind != "fires")
			{
				PrintError(file + " stays on: use `inject`");
				continue;
			}
			if (seed >= 0)
				DrawPushes(read, (uint32_t)seed);
			for (Pulse::Distortion& d : read.distortions)
				if (zero)
					std::fill(d.up.begin(), d.up.end(), 0.0f);
			if (joins && (uint64_t)run.position + how.slots >= context)
			{
				PrintError("it does not fit in the context");
				continue;
			}
			size_t freed = held.size();
			double hashed = 0;
			bool same = false; // With the circuits that stay out: only what the memory did.
			StartRun(empty, model, STORAGE_DECODE, context);
			if (!Pulse::RunAlone(circuits, sockets, error, [&]
				{
					double start = GetSeconds();
					uint64_t before = HashWeights(model);
					hashed = GetSeconds() - start;
					bool good = FireCircuit(live, empty, how, read, error);
					start = GetSeconds();
					same = before == HashWeights(model);
					hashed += GetSeconds() - start;
					return good;
				}))
			{
				PrintError(error);
				continue;
			}
			if (joins)
			{
				const ModelConfig& c = model.config;
				uint32_t at = run.position, total = at + empty.position;
				YarnRope turn = run.yarn;
				turn.magnitude = 1; // The keys have it already.
				for (uint32_t i = 0; i < c.layers; i++)
				{
					if (model.layers[i].linear)
						continue;
					AttentionState& to = run.attention[i];
					AttentionState& from = empty.attention[i];
					for (uint32_t p = 0; p < empty.position; p++)
						RotateHeads(from.keys.data() + (size_t)p * c.kvHeads * c.headDim, c.kvHeads, c.headDim, c.rotaryDim, at, c.ropeTheta, turn);
					RoundHalfList(from.keys);
					to.keys.insert(to.keys.end(), from.keys.begin(), from.keys.end());
					to.values.insert(to.values.end(), from.values.begin(), from.values.end());
					to.indexKeys.insert(to.indexKeys.end(), from.indexKeys.begin(), from.indexKeys.end());
					PoolIndexBlocks(run, model.layers[i], to, total / c.blockSize);
					if (to.kept == at)
						to.kept = total;
				}
				run.position = total;
				for (uint32_t k = 0; k < how.slots; k++)
					held.push_back(how.symbol + (int32_t)k);
				rows = RouteRows{};
				mark = InjectMark{};
				PrintLine("{\"event\":\"add\",\"slots\":" + std::to_string(how.slots) + ",\"at\":" + std::to_string(at) + ",\"weights_same\":" + (same ? "true" : "false") + ",\"left\":\"" + writeHash(HashState(run)) + "\",\"seconds\":" + WriteReal(GetSeconds() - begin - hashed, 5) + "}");
				continue;
			}
			forget();
			empty.sockets = &circuits.sockets;
			run = std::move(empty);
			double seconds = GetSeconds() - begin - hashed;
			held.resize(how.slots);
			std::iota(held.begin(), held.end(), how.symbol);
			PrintLine("{\"event\":\"fire\",\"slots\":" + std::to_string(how.slots) + ",\"freed\":" + std::to_string(freed) + ",\"weights_same\":" + (same ? "true" : "false") + ",\"left\":\"" + writeHash(HashState(run)) + "\",\"seconds\":" + WriteReal(seconds, 5) + "}");
			continue;
		}
		if (order == "eject")
		{
			std::erase_if(live.circuits, [&](const Pulse::Circuit& each) { return std::find(circuits.names.begin(), circuits.names.end(), each.name) == circuits.names.end(); });
			Pulse::RefreshLive(live);
			forget();
			PrintLine("{\"event\":\"eject\"}");
			continue;
		}
		if (order == "weights")
		{
			PrintLine("{\"event\":\"weights\",\"weights\":\"" + writeHash(HashWeights(model)) + "\"}");
			continue;
		}
		if (order == "measure" || order == "nudge")
		{
			double kl = 0, same = 0;
			for (int32_t token; words >> token;)
				tokens.push_back(token);
			if (tokens.empty() || std::any_of(tokens.begin(), tokens.end(), [&](int32_t t) { return t < 0 || (uint32_t)t >= model.config.vocab; }))
				PrintError("no text, or a token that the model does not have");
			else if (order == "measure" && !circuits.rules.all.list.empty())
				PrintError("a circuit with rules is in: they act only while an answer is written, and `measure` writes none. Compare two answers of `ask`");
			else if (!Pulse::PlugAnswer(circuits, sockets, (uint32_t)tokens.size() - 1, error) || !MeasureLive(live, circuits.sockets, order == "nudge", tokens, kl, same, error))
				PrintError(error);
			else
				PrintLine("{\"event\":\"" + order + "\",\"kl\":" + WriteReal(kl, 6) + ",\"same\":" + WriteReal(same, 5) + ",\"tokens\":" + std::to_string(tokens.size()) + "}");
			continue;
		}
		if (order == "sleep")
		{
			double begin = GetSeconds();
			std::string file, size, more;
			words >> file >> size >> more;
			int segment = size.empty() ? 0 : atoi(size.c_str());
			Route route;
			RouteReport report;
			uint64_t bytes = 0;
			if (file.empty() || (!size.empty() && segment <= 0 && size != "0") || (!more.empty() && more != "inner"))
				PrintError("usage: sleep FILE [SEGMENT [inner]]");
			else if (!clean)
				PrintError("something is plugged, or was when this was read");
			else if (!rows.count || rows.count != held.size())
				PrintError("no good rows for what is held");
			else if (!BuildRoute(run, rows, (uint32_t)segment, route, report, error) || !WriteRoute(file, route, more.empty() ? nullptr : &rows, bytes, error))
				PrintError(error);
			else
			{
				std::string misses;
				for (size_t i = 0; i < std::min<size_t>(32, report.misses.size()); i++)
				{
					const RouteMiss& miss = report.misses[i];
					misses += (i ? ",[" : "[") + std::to_string(miss.step) + "," + std::to_string(miss.token) + "," + std::to_string(miss.wanted) + "," + std::to_string(miss.rival) + "," + WriteReal(miss.gap, 5) + "]";
				}
				PrintLine("{\"event\":\"sleep\",\"steps\":" + std::to_string(route.count) + ",\"wires\":" + std::to_string(route.segments.size()) + ",\"pushed\":" + std::to_string(report.pushed) + ",\"alone\":" + std::to_string(report.alone) + ",\"missed\":" + std::to_string(report.missed) + ",\"carried\":" + std::to_string(route.carried.size()) + ",\"missed_steps\":[" + misses + "],\"least\":" + WriteReal(report.least, 5) + ",\"bytes\":" + std::to_string(bytes) + ",\"seconds\":" + WriteReal(GetSeconds() - begin, 5) + "}");
			}
			continue;
		}
		if (order == "wake")
		{
			double begin = GetSeconds();
			std::string file, way;
			words >> file >> way;
			bool inner = way == "inner";
			if (inner && !(words >> way))
				way.clear();
			Route route;
			if (file.empty() || (!way.empty() && way != "nowire" && way != "shuffled"))
				PrintError("usage: wake FILE [inner] [nowire|shuffled]");
			else if (!held.empty())
				PrintError("something is already held");
			else if (!clean)
				PrintError("something is plugged");
			else if (!ReadRoute(file, route, error))
				PrintError(error);
			else
			{
				forget();
				WakeWay how = way == "nowire" ? WAKE_NO_WIRE : way == "shuffled" ? WAKE_SHUFFLED : WAKE_ROUTE;
				if (inner)
				{
					double fire = GetSeconds();
					std::vector<int32_t> said;
					if (!FireRoute(run, route, how, said, error))
					{
						PrintError(error);
						continue;
					}
					double read = GetSeconds();
					bool same = HashTokens(said) == route.hash;
					if (how == WAKE_ROUTE)
					{
						if (!same)
						{
							PrintError("the inner fire did not say the conversation");
							continue;
						}
						// As a question is read; the token it makes is not run and not kept.
						collecting = true;
						options.generate = 1;
						options.most = 0;
						options.blockDone = collect; // The rows, for a later sleep.
						PredictResult result;
						bool good = RunPredict(run, said, options, nullptr, result, error);
						if (!good || !result.finite || run.position != said.size())
						{
							forget();
							PrintError(!good ? error : !result.finite ? "a score was not a number" : "the state lost count of the tokens");
							continue;
						}
						held = said;
						matchRows();
					}
					double end = GetSeconds();
					PrintLine("{\"event\":\"wake\",\"steps\":" + std::to_string(said.size()) + ",\"same_hash\":" + (same ? "true" : "false") + ",\"carried\":" + std::to_string(route.carried.size()) + ",\"fire_seconds\":" + WriteReal(read - fire, 5) + ",\"read_seconds\":" + WriteReal(end - read, 5) + ",\"seconds\":" + WriteReal(end - begin, 5) + "}");
					continue;
				}
				collecting = true;
				bool good = WakeRoute(run, route, how, collect, held, error);
				if (!good)
				{
					forget();
					PrintError(error);
					continue;
				}
				matchRows();
				PrintLine("{\"event\":\"wake\",\"steps\":" + std::to_string(held.size()) + ",\"same_hash\":" + (HashTokens(held) == route.hash ? "true" : "false") + ",\"carried\":" + std::to_string(route.carried.size()) + ",\"seconds\":" + WriteReal(GetSeconds() - begin, 5) + "}");
			}
			continue;
		}
		words >> options.generate >> stop;
		for (int32_t token; words >> token;)
			tokens.push_back(token);
		bool known = std::all_of(tokens.begin(), tokens.end(), [&](int32_t t) { return t >= 0 && (uint32_t)t < model.config.vocab; });
		if (order != "ask" || tokens.empty() || options.generate == 0 || !known || tokens.size() + options.generate > context)
		{
			PrintError("bad question");
			continue;
		}
		options.most = 0;
		options.stops = { stop };
		if (held.size() >= tokens.size() || !std::equal(held.begin(), held.end(), tokens.begin()))
			forget();
		if (!Pulse::PlugAnswer(circuits, sockets, (uint32_t)tokens.size() - 1, error))
		{
			PrintError(error);
			continue;
		}
		run.touched = run.touched || !live.circuits.empty() || !circuits.names.empty();
		collecting = !aside.set && sockets.plugs.empty() && !run.touched && rows.count == held.size();
		options.blockDone = [&](BlockWork& work, uint32_t layer)
		{
			collect(work, layer);
		};
		std::vector<int32_t> fresh(tokens.begin() + held.size(), tokens.end());
		g_stop = false; // Before `start`: who reads it may already want to stop.
		PrintLine("{\"event\":\"start\",\"held\":" + std::to_string(held.size()) + ",\"new\":" + std::to_string(fresh.size()) + "}");
		PredictResult result;
		size_t told = 0;
		double seconds = 0;
		const char* reason = "limit";
		auto tell = [&]
		{
			if (told < result.tokens.size())
				PrintLine("{\"event\":\"tokens\",\"ids\":[" + WriteIds(result.tokens, told) + "],\"read_seconds\":" + WriteReal(result.promptSeconds, 5) + ",\"seconds\":" + WriteReal(seconds, 5) + "}");
			told = result.tokens.size();
		};
		auto progress = [&](const PredictRound& round)
		{
			seconds += round.seconds;
			tell();
			if (g_stop && !result.stopped)
				throw StopAnswer{}; // Between two tokens: `run` holds all but the last one.
		};
		auto reading = [&](uint32_t done) { PrintLine("{\"event\":\"reading\",\"done\":" + std::to_string(done) + ",\"of\":" + std::to_string(fresh.size()) + "}"); };
		bool good = true;
		try
		{
			good = circuits.rules.all.list.empty() ? RunPredict(run, fresh, options, nullptr, result, error, progress, reading)
				: Pulse::PredictWithRules(circuits, run, tokens, fresh, options, result, error, progress, reading);
			reason = result.stopped ? "stop" : "limit";
		}
		catch (const StopAnswer&)
		{
			reason = "cancel";
		}
		tell();
		held = tokens;
		if (!result.tokens.empty())
			held.insert(held.end(), result.tokens.begin(), result.tokens.end() - 1);
		if (!good || !result.finite || run.position != held.size())
		{
			forget();
			PrintError(!good ? error : !result.finite ? "a score was not a number" : "the state lost count of the tokens");
			continue;
		}
		matchRows();
		PrintLine(std::string("{\"event\":\"end\",\"reason\":\"") + reason + "\",\"tokens\":" + std::to_string(result.tokens.size()) + ",\"read_seconds\":" + WriteReal(result.promptSeconds, 5) + ",\"seconds\":" + WriteReal(seconds, 5) + "}");
	}
	return 0;
}
