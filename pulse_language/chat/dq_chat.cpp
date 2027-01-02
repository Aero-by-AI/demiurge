// The Demiurge kept open for a conversation. One question per line on stdin, one JSON object per line on stdout.
//
// dq_chat MODEL.gguf CONTEXT [--any-shape] [--plugs FILE]
//   ask GENERATE STOP ID ID ...   the whole conversation in tokens. What was already read is not read again.
//   plug PLUG                     changes the strength of a piece from the next word on (PlugList.h). 1 takes the plug away.
//   unplug                        all of them. The next question is read again from the start.
//   plugs                         tells what is plugged.
//   pulse FILE                    puts in the circuits of a compiled file of Pulse (PulseChat.h). The conversation goes on.
//                                 A file says which model it was made for (ModelMark.h); one of another model, or that does not say it, is refused.
//                                 model=any at the end, in `pulse`, `inject` and `fire`: it goes in anyway. told: what is worth knowing of it.
//                                 doubt: why one does not count as proven in this model, or empty. sharing: who changes the same layers.
//   stamp FILE                    writes in the file that it is good for this model too: one that is old, or that was proved in both.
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
//   inject FILE [dose=1] [draw=SEED] [zero=1] [model=any]   leaves what is held and starts empty, with that change on. draw, zero: controls.
//   eject                         takes the change away and starts empty.
//   kindle FILE [slots=32] [symbol=ID] [steps=15] [turns=12] [recipe=FILE]   what is held becomes a circuit that fires once (FireOnce.h). What is held stays.
//                                 recipe: a compiled memory of Pulse, for the name and the slots. The circuits that are in go out for the solve and come back.
//   fire FILE [draw=SEED] [zero=1] [model=any]   starts empty: circuit in, its symbols once with no output, circuit out. `held` then has only the symbols.
//   add FILE [model=any]          fires beside what is held: its symbols come after it, and the conversation goes on. Only what they left in the attention comes;
//                                 the linear memories stay as they were. `at`: where its symbols begin.
//   ssm keep, ssm put             keeps a copy of the linear memories; puts it in the place of the ones of now. What the attention holds stays.
//   between ID ID ...             what `fire` will always be followed by (the system turn): `kindle` solves each question after it. Alone: nothing.
//   weights                       a hash of the matrices a circuit can change.
//   measure ID ID ...             a text read from empty, without and with all that is in (change, plugs, circuits): how far the scores move.
//                                 With a circuit that has rules it is refused. `nudge ID ...`: one last bit instead.
//   mark, back                    keeps the place of the conversation; comes back to it, with no word read again.
//   held                          the tokens held.
//   state                         a hash of the whole state.
//   learned                       what was learned with this model, and what it saved (Learned.h).
//   learned forget                erases it, of this model only.
//   LEARN_DIR                     the folder where each model has its own; not set: nothing is learned. LEARN_GB: the most each takes, 2.
//                                 LEARN_FREE_GB: what stays free on the disk, 3. LEARN_GUESSES: the most in a round, 8; 0: none. With them, or on
//                                 a state taken from a file, `sleep` has no good rows.
//   ROUTE_GB                      memory for what a route is made of, 1 GB if not set; past it, it is dropped and `route` says so. 0: none.
//   SIGUSR1                       stops the answer after the token being made.

#include <atomic>
#include <csignal>
#include <cstring>
#include <iostream>
#include <sstream>

#include "../../direct_query/src/ExpertPlan.h"
#include "../../direct_query/src/FireOnce.h"
#include "../../direct_query/src/Inject.h"
#include "../../direct_query/src/Learned.h"
#include "../../direct_query/src/Lines.h"
#include "../../direct_query/src/PlugList.h"
#include "../../direct_query/src/Predict.h"
#include "../../direct_query/src/ResourceManager.h"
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
	auto knob = [](const char* name, double value) { const char* text = getenv(name); return text ? atof(text) : value; };
	cache.guesses = (uint32_t)knob("GUESSES", 8);
	cache.learn = (float)knob("LEARN", 0.2);
	cache.ahead = (uint32_t)knob("AHEAD", 1);
	cache.life = knob("LIFE", cache.life);
	g_readThreads = (int)knob("READ_THREADS", 0); // For the question; the answer keeps the ones of OMP_NUM_THREADS.
	g_writeThreads = g_readThreads ? omp_get_max_threads() : 0;
	const char* keepText = getenv("KEEP"); // 0: what was read for the question is not kept for the answer.
	cache.countOnce = knob("COUNT_ONCE", 0) > 0;
	cache.firstReady = knob("FIRST_READY", 0) > 0;
	cache.inOrder = knob("IN_ORDER", 0) > 0;
	cache.keep = !keepText || atoi(keepText) > 0;
	// RESOURCES=1: CACHE_GB is the most the cache may take. It opens with what the memory free now allows and from then on
	// grows and gives back while the engine runs (ResourceManager.h). RESERVE_GB, GROW_GB, START_GB, CALM: its rules. LOOK: seconds between looks.
	bool manage = knob("RESOURCES", 0) > 0 && cacheGb > 0;
	MemoryRules rules;
	rules.reserve = (uint64_t)(knob("RESERVE_GB", rules.reserve / 1e9) * 1e9);
	rules.step = (uint64_t)(knob("GROW_GB", rules.step / 1e9) * 1e9);
	rules.start = (uint64_t)(knob("START_GB", rules.start / 1e9) * 1e9);
	rules.calm = knob("CALM", rules.calm);
	uint64_t cacheMost = (uint64_t)(cacheGb * 1e9), cacheBytes = cacheMost;
	if (manage)
	{
		MachineMemory memory = ReadMachineMemory();
		if (!memory.known)
			manage = false;
		else // The output layer may go to the card later: counted here as held, and the cache grows after.
			cacheBytes = PlanCacheStart(memory.available, getenv("NO_HOLD") ? 0 : HoldSharedWeights(model, "", false), cacheMost, rules);
	}
	// HOMES=auto: the engine chooses where the experts live, by the room of each place and by the time each one takes, measured
	// when it opens (ExpertPlan.h): all in memory, all on the card, or part with the rest on the disk. Here, the memory: all of
	// them, when they fit in what is free now. CACHE_GB and CARD_GB, when given, are still the most each place may take.
	// CARD_RESERVE_GB: memory of the card left to the other programs. FILLERS: threads that bring experts while the readers rest.
	// HOME_MARGIN: the part of the time of the disk the card may take and still hold experts (0.5). HOME_BLOCK: experts in each
	// block of memory asked of the card (256). QUESTION_CARD=0: the question reads the disk alone, as before; without it the
	// question takes from the card the experts that are whole there.
	const char* homesText = getenv("HOMES");
	bool homes = homesText && std::string(homesText) == "auto" && cacheGb > 0;
	if (homes)
	{
		uint64_t all = (uint64_t)model.config.layers * model.config.experts * MeasureExpertRoom(model), want = all + rules.reserve;
		MachineMemory memory = ReadMachineMemory();
		bool allowed = !cacheText || cacheMost >= all;
		bool fits = memory.known ? PlanCacheStart(memory.available, getenv("NO_HOLD") ? 0 : HoldSharedWeights(model, "", false), want, rules) >= want : cacheText != nullptr;
		if (allowed && fits)
			cacheMost = cacheBytes = all;
	}
	if (cacheGb > 0 && !OpenExpertCache(model, cacheBytes, (uint32_t)knob("READERS", 4), manage ? cacheMost : 0))
		std::cerr << "the experts are left to the memory of the system" << std::endl;
	// CARD=1: the output layer on the NVIDIA card, and what is left of its memory for experts. CARD_OUTPUT=0 or CARD_GB=0 leaves one of the two out.
	const char* cardText = getenv("CARD");
	const char* cardGbText = getenv("CARD_GB");
	const char* cardOutputText = getenv("CARD_OUTPUT");
	if (cardText && atoi(cardText) > 0)
	{
		if (!OpenCardLink(WriteCardKernels(), error))
			std::cerr << "no card: " << error << std::endl;
		else
		{
			const GgufTensor* tensor = FindTensor(model.file, model.output.tensor);
			if ((!cardOutputText || atoi(cardOutputText) > 0) && !OpenCardOutput(model.output, !tensor || tensor->edited, error))
				std::cerr << "the output layer stays on the processor: " << error << std::endl;
			// CARD_LINEAR=1: the large matrices of the linear layers too. CARD_SHARE: part of the rows of the first one that the processor does meanwhile; CARD_SHARE_OUT, of the second (1: all).
			if (knob("CARD_LINEAR", 0) > 0)
			{
				std::vector<const LayerWeights*> linear;
				for (const LayerWeights& layer : model.layers)
				{
					bool good = layer.linear;
					for (const WeightView* view : { &layer.ssmQkv, &layer.ssmOut })
						if (good)
						{
							const GgufTensor* matrix = FindTensor(model.file, view->tensor);
							good = matrix && !matrix->edited;
						}
					linear.push_back(good ? &layer : nullptr);
				}
				if (!OpenCardLinear(linear, std::clamp(knob("CARD_SHARE", 0.3), 0.0, 1.0), std::clamp(knob("CARD_SHARE_OUT", 0.3), 0.0, 1.0), error))
					std::cerr << "the linear layers stay on the processor: " << error << std::endl;
			}
			uint64_t left = GetCardFree(), spare = 300 << 20;
			left = left > spare ? left - spare : 0;
			if (cardGbText)
				left = std::min(left, (uint64_t)(atof(cardGbText) * 1e9));
			uint64_t piece = 0;
			for (const auto& views : cache.views)
				for (const WeightView* view : views)
					piece = std::max(piece, view->rows * view->rowBytes);
			bool even = std::adjacent_find(cache.offsets.begin(), cache.offsets.end(), std::not_equal_to<>()) == cache.offsets.end(); // An expert moves to the card while another takes its room: the pieces must start at the same places.
			if (!homes && cacheGb > 0 && left > 0 && even && !OpenCardStore(left, piece, cache.place.size()))
				std::cerr << "no experts on the card" << std::endl;
			std::cerr << "card: output layer " << (GetCardOutput().open ? "yes" : "no") << ", linear layers " << (GetCardLinear().open ? "yes" : "no") << ", room for " << GetCardStore().slots.size() << " experts" << std::endl;
			// RESOURCES=1: each product goes to the card only while the card hands it back sooner than the processor (CardChoice.h).
			// CARD_WINDOW: products in one judgement of the linear layers; CARD_MARGIN: how much the card has to win by to come back.
			if (knob("RESOURCES", 0) > 0)
			{
				CardChoices& choices = GetCardChoices();
				for (CardChoice* choice : { &choices.linearIn, &choices.linearOut, &choices.output })
				{
					choice->on = true;
					choice->window = (uint32_t)std::max(1.0, knob("CARD_WINDOW", 30));
					choice->margin = knob("CARD_MARGIN", choice->margin);
					choice->firstWait = (uint32_t)std::max(1.0, knob("CARD_WAIT", choice->firstWait));
					choice->cost = knob("CARD_COST", 1);
				}
				choices.output.window = std::max(1u, choices.linearIn.window / 8); // One product for each token: 3 tokens in a judgement, and one in 25 on the processor.
				choices.output.refresh = 8;
				std::cerr << "resources: each product goes to the card while the card is the faster one" << std::endl;
			}
		}
		error.clear();
	}
	if (homes && !cache.entries.empty())
	{
		// After the output layer and the linear ones took their memory of the card: what is left is what the experts may have.
		HomeTimes times = ProbeExpertHomes(cache);
		uint64_t piece = 0;
		for (const auto& views : cache.views)
			for (const WeightView* view : views)
				piece = std::max(piece, view->rows * view->rowBytes);
		bool even = std::adjacent_find(cache.offsets.begin(), cache.offsets.end(), std::not_equal_to<>()) == cache.offsets.end();
		HomeRoom room;
		room.experts = (uint32_t)cache.place.size();
		room.roomBytes = cache.slotBytes;
		room.slotBytes = 3 * piece;
		room.memoryBytes = cache.entries.size() * cache.slotBytes;
		room.cardFree = GetCardLink().open && even ? GetCardFree() : 0;
		room.cardReserve = (uint64_t)(knob("CARD_RESERVE_GB", 2) * 1e9);
		if (cardGbText)
			room.cardMost = (uint64_t)(atof(cardGbText) * 1e9);
		HomePlan plan = PlanExpertHomes(room, times, knob("HOME_MARGIN", HOME_MARGIN));
		if (plan.cardSlots > 0 && !OpenCardBlocks(piece, cache.place.size(), plan.cardSlots, (uint32_t)std::max(1.0, knob("HOME_BLOCK", HOME_BLOCK_SLOTS)), cache.lock))
			std::cerr << "no experts on the card" << std::endl;
		OpenExpertHomes(plan, times, (uint32_t)std::max(1.0, knob("FILLERS", knob("READERS", 4))), room.cardReserve, knob("QUESTION_CARD", 1) > 0);
		std::cerr << "homes: " << WriteExpertHomes() << std::endl;
	}
	if (cacheGb > 0 && !getenv("NO_HOLD"))
		std::cerr << "weights of every token held in memory: " << HoldSharedWeights(model, GetCardOutput().open ? "output.weight" : "") / 1000000 << " MB" << std::endl;
	GetResources().each = std::max(0.001, knob("LOOK", GetResources().each));
	if (manage && OpenResources(rules))
		std::cerr << "resources: the cache of experts starts with " << (uint64_t)cache.open * cache.slotBytes / 1000000 << " MB, " << cacheMost / 1000000 << " MB at most, and keeps " << rules.reserve / 1000000 << " MB of the system free" << std::endl;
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
	Learned& learned = GetLearned();
	uint64_t origin = 0;       // Of what is held (PlaceHead).
	bool strange = false;      // What is held did not come from reading: it is not learned.
	if (const char* root = getenv("LEARN_DIR"); root && *root)
	{
		learned.mostBytes = (uint64_t)(knob("LEARN_GB", 2) * 1e9);
		learned.leastFree = (uint64_t)(knob("LEARN_FREE_GB", 3) * 1e9);
		if (OpenLearned(learned, model, root, error))
			std::cerr << "learned: " << WriteLearned(learned) << std::endl;
		else
			std::cerr << "nothing is learned: " << error << std::endl;
		error.clear();
	}
	uint32_t learnGuesses = (uint32_t)std::clamp(knob("LEARN_GUESSES", 8), 0.0, 32.0);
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
		origin = 0;
		strange = false;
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
	ModelMark ours;
	auto getMark = [&] // Of this model, read from its files the first time that an order needs it.
	{
		return !ours.name.empty() || MakeModelMark(model, ours, error);
	};
	auto writeTold = [](const std::string& told) { return told.empty() ? "" : ",\"told\":\"" + EscapeJson(told) + "\""; };
	auto tellCircuits = [&](const std::string& told)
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
			std::string sharing;
			for (const std::string& other : Pulse::ListSharing(circuits.live, name))
				sharing += (sharing.empty() ? "\"" : ",\"") + EscapeJson(other) + "\"";
			list += std::string(list.empty() ? "" : ",") + "{\"name\":\"" + EscapeJson(name) + "\",\"weights\":" + std::to_string(circuit.distortions.size()) + ",\"always\":" + std::to_string(circuit.always.size()) + ",\"last_word\":" + std::to_string(Pulse::ListActions(circuit).size()) + ",\"rules\":" + std::to_string(rules)
				+ ",\"doubt\":\"" + EscapeJson(circuits.doubts[name]) + "\",\"sharing\":[" + sharing + "]}";
		}
		PrintLine("{\"event\":\"circuits\",\"circuits\":[" + list + "],\"matrices\":" + std::to_string(circuits.live.changed.size()) + writeTold(told) + "}");
	};
	auto hasNameless = [&] { return std::any_of(live.circuits.begin(), live.circuits.end(), [&](const Pulse::Circuit& each) { return std::find(circuits.names.begin(), circuits.names.end(), each.name) == circuits.names.end(); }); };
	PrintLine("{\"event\":\"ready\",\"context\":" + std::to_string(context) + "}");

	for (std::string text; WarmUntilAsked(learned), std::getline(std::cin, text);)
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
			bool any = order == "pulse" && TakeAnyModel(rest);
			std::string told;
			if (order == "pulse" && Pulse::IsMemoryFile(rest))
				PrintError(rest + " is a memory: it does not stay in, it fires once, by `fire`");
			else if ((order == "pulse" && !((any || getMark()) && Pulse::InjectFile(circuits, rest, any ? nullptr : &ours, told, error))) || (order == "unpulse" && !Pulse::EjectNamed(circuits, rest, error)))
				PrintError(error);
			else
				tellCircuits(told);
			continue;
		}
		if (order == "stamp")
		{
			std::string file;
			std::getline(words >> std::ws, file);
			bool added = false;
			if (file.empty())
				PrintError("usage: stamp FILE");
			else if (!getMark() || !Pulse::StampFile(file, ours, added, error))
				PrintError(error);
			else
				PrintLine("{\"event\":\"stamp\",\"model\":\"" + EscapeJson(ours.name) + "\",\"added\":" + (added ? "true" : "false") + "}");
			continue;
		}
		bool clean = sockets.plugs.empty() && !run.touched && live.circuits.empty() && circuits.names.empty();
		if (order == "route")
		{
			PrintLine("{\"event\":\"route\",\"steps\":" + std::to_string(rows.count) + ",\"good\":" + (clean && rows.count && rows.count == held.size() ? "true" : "false") + "}");
			continue;
		}
		if (order == "expert_device")
		{
			std::string requested;
			bool available = g_residentRows && GetCardStore().open && !model.layers.empty() && model.layers.front().expertGate.type == TYPE_Q8_0;
			bool good = !(words >> requested) || requested == "cpu" || (requested == "gpu" && available);
			if (!good)
			{
				PrintError("the experts cannot be multiplied on the card with this model or this card");
				continue;
			}
			if (!requested.empty())
				g_residentEnabled = requested == "gpu";
			PrintLine(std::string("{\"event\":\"expert_device\",\"available\":") + (available ? "true" : "false") + ",\"enabled\":" + (available && g_residentEnabled ? "true" : "false") + "}");
			continue;
		}
		if (order == "held")
		{
			PrintLine("{\"event\":\"held\",\"ids\":[" + WriteIds(held, 0) + "]}");
			continue;
		}
		if (order == "learned")
		{
			if (words >> order && order == "forget")
				ForgetLearned(learned);
			PrintLine(WriteLearned(learned));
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
			else if (!getMark() || !MakeInject(run, nullptr, probes, how, made, report, error) || !WriteMemory(file, GetCircuit(made, "memory"), "stays", ours, bytes, error))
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
			bool zero = false, any = false;
			std::string told;
			words >> file;
			bool good = !file.empty();
			for (std::string word; words >> word;)
				if (word.rfind("dose=", 0) == 0)
					dose = atof(word.c_str() + 5);
				else if (word.rfind("draw=", 0) == 0)
					seed = atoll(word.c_str() + 5);
				else if (word == "zero=1")
					zero = true;
				else if (word == "model=any")
					any = true;
				else
					good = false;
			if (!good)
				PrintError("usage: inject FILE [dose=1] [draw=SEED] [zero=1] [model=any]");
			else if (!circuits.names.empty())
				PrintError("take the other circuits out first");
			else if (std::string note; !(any || getMark()) || !ReadMemory(file, any ? nullptr : &ours, read, note, told, error) || note != "stays")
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
				PrintLine("{\"event\":\"inject\",\"places\":" + std::to_string(read.distortions.size()) + ",\"freed\":" + std::to_string(freed) + ",\"position\":" + std::to_string(run.position) + ",\"seconds\":" + WriteReal(GetSeconds() - begin, 5) + writeTold(told) + "}");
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
				if (!getMark() || !Pulse::RunAlone(circuits, sockets, error, [&] { return KindleCircuit(live, empty, how, run, probes, made, report, error); }) || !WriteMemory(file, made, "fires " + std::to_string(how.slots) + " " + std::to_string(how.symbol), ours, bytes, error))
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
				strange = true;
			}
			PrintLine("{\"event\":\"ssm\",\"held\":" + std::to_string(held.size()) + "}");
			continue;
		}
		if (order == "fire" || order == "add")
		{
			double begin = GetSeconds();
			std::string file, note, kind, told;
			Pulse::Circuit read;
			FireOptions how;
			RunState empty;
			int64_t seed = -1;
			bool joins = order == "add", whole = !held.empty() && !aside.set, zero = false, any = false, good = (bool)(words >> file);
			for (std::string word; words >> word;)
				if (word.rfind("draw=", 0) == 0)
					seed = atoll(word.c_str() + 5);
				else if (word == "zero=1")
					zero = true;
				else if (word == "model=any")
					any = true;
				else
					good = false;
			if (!good || !sockets.plugs.empty() || hasNameless())
			{
				PrintError(good ? "something is plugged, or a circuit is in" : "usage: " + order + " FILE [draw=SEED] [zero=1] [model=any]");
				continue;
			}
			for (uint32_t i = 0; i < model.config.layers; i++) // Places in files, or hidden, are not joined.
				whole = whole && (model.layers[i].linear || (run.attention[i].past.empty() && run.attention[i].indexFrom == 0 && run.attention[i].seenFrom == 0));
			if (joins && !whole)
			{
				PrintError("nothing is held to add to");
				continue;
			}
			if (!(any || getMark()) || !ReadMemory(file, any ? nullptr : &ours, read, note, told, error))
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
				strange = true; // `origin` tells only the first memory, and the symbols of two memories are the same tokens.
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
			{
				std::ifstream fired(file, std::ios::binary);
				std::string bytes((std::istreambuf_iterator<char>(fired)), std::istreambuf_iterator<char>());
				int64_t ways[2] = { seed, zero };
				origin = HashBytes(ways, sizeof(ways), HashBytes(bytes.data(), bytes.size()));
			}
			std::iota(held.begin(), held.end(), how.symbol);
			PrintLine("{\"event\":\"fire\",\"slots\":" + std::to_string(how.slots) + ",\"freed\":" + std::to_string(freed) + ",\"weights_same\":" + (same ? "true" : "false") + ",\"left\":\"" + writeHash(HashState(run)) + "\",\"seconds\":" + WriteReal(seconds, 5) + writeTold(told) + "}");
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
						strange = true;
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
				strange = true;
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
		options.collectDiagnostics = knob("PARTS", 1) > 0;
		if (held.size() >= tokens.size() || !std::equal(held.begin(), held.end(), tokens.begin()))
			forget();
		bool alone = sockets.plugs.empty() && live.circuits.empty() && circuits.names.empty();
		strange = strange || !alone || (run.touched && !origin);
		bool pure = learned.on && !strange && !aside.set; // The model alone, or after the memory of `origin`.
		size_t before = held.size();
		if (pure)
			if (uint32_t taken = TakePlace(learned, run, tokens, origin, (uint32_t)held.size()))
			{
				held.assign(tokens.begin(), tokens.begin() + taken);
				rows = RouteRows{};
				run.touched = origin != 0; // As `fire` leaves it.
			}
		size_t reused = held.size() - before, learnFrom = held.size();
		if (!learned.problem.empty())
			std::cerr << "learned: " << learned.problem << std::endl;
		learned.problem.clear();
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
		g_stop = false; // Before `start`: who reads it may already want to stop.
		PrintLine("{\"event\":\"start\",\"held\":" + std::to_string(held.size()) + ",\"new\":" + std::to_string(tokens.size() - held.size()) + (learned.on ? ",\"reused\":" + std::to_string(reused) + ",\"load_seconds\":" + WriteReal(reused ? learned.loadSeconds : 0, 4) : "") + "}");
		size_t toRead = tokens.size() - held.size(), alreadyRead = 0;
		double firstSeconds = 0;
		if (uint32_t shared = pure ? FindShared(learned, tokens, origin, (uint32_t)held.size()) : 0)
		{
			// Another text started like this one: the common part is read first and gets a place. The token this makes is not run and not kept.
			std::vector<int32_t> common(tokens.begin() + held.size(), tokens.begin() + shared);
			PredictOptions once = options;
			PredictResult result;
			once.generate = 1;
			if (!RunPredict(run, common, once, nullptr, result, error, nullptr, [&](uint32_t done) { PrintLine("{\"event\":\"reading\",\"done\":" + std::to_string(done) + ",\"of\":" + std::to_string(toRead) + "}"); }) || !result.finite || run.position != shared)
			{
				forget();
				PrintError(!error.empty() ? error : "the common beginning was not read well");
				error.clear();
				continue;
			}
			alreadyRead = common.size();
			firstSeconds = result.promptSeconds;
			held.assign(tokens.begin(), tokens.begin() + shared);
			matchRows();
			SavePlace(learned, run, held, origin, true);
		}
		std::vector<int32_t> fresh(tokens.begin() + held.size(), tokens.end());
		PathGuesser paths;
		uint32_t rooms = GetExpertCache().open / (4 * std::max(1u, model.config.expertsUsed)); // Tokens whose experts the cache takes together (RunExpertsBlock).
		bool guessing = pure && learnGuesses > 0 && circuits.rules.all.list.empty() && (cacheGb <= 0 || rooms > 1);
		if (guessing)
		{
			LearnPaths(learned, tokens, learnFrom);
			learnFrom = tokens.size();
			StartPathGuesser(paths, learned, tokens, fresh.size());
			options.most = cacheGb <= 0 ? learnGuesses : std::min(learnGuesses, rooms - 1);
			options.check = GetCheckCost(learned.numbers);
			if (options.check > LEARN_DEAR)
			{
				options.check = LEARN_DEAR;
				options.most = learned.numbers.answers % LEARN_TRY == LEARN_TRY - 1 ? std::min(options.most, LEARN_TRY_MOST) : 0;
			}
			learned.numbers.answers++;
			options.ask = 0; // Asking costs nothing.
			options.learn = false; // The paths count their own right and wrong.
		}
		PredictResult result;
		uint64_t residentAtStart = g_residentMatrices;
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
			if (pure)
				LearnRound(learned.numbers, round);
			if (g_stop && !result.stopped)
				throw StopAnswer{}; // Between two tokens: `run` holds all but the last one.
		};
		auto reading = [&](uint32_t done) { PrintLine("{\"event\":\"reading\",\"done\":" + std::to_string(alreadyRead + done) + ",\"of\":" + std::to_string(toRead) + "}"); };
		bool good = true;
		try
		{
			good = circuits.rules.all.list.empty() ? RunPredict(run, fresh, options, guessing ? &paths.guesser : nullptr, result, error, progress, reading, tell)
				: Pulse::PredictWithRules(circuits, run, tokens, fresh, options, result, error, progress, reading, tell);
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
		std::string parts, totals;
		for (int i = 0; i < PART_COUNT; i++)
		{
			parts += std::string(",\"") + PART_NAMES[i] + "\":" + WriteReal(1000 * result.answerParts[i] / std::max<size_t>(1, result.rounds.size()), 4);
			totals += std::string(i ? ",\"" : "\"") + PART_NAMES[i] + "\":" + WriteReal(result.answerParts[i], 7);
		}
		std::string readParts; // Seconds of each part while the question was read.
		for (int i = 0; i < PART_COUNT; i++)
			readParts += std::string(",\"") + PART_NAMES[i] + "\":" + WriteReal(result.promptParts[i], 4);
		if (knob("PARTS", 1) > 0) PrintLine("{\"event\":\"read_parts\",\"experts\":" + std::to_string(result.promptExperts) + ",\"disk_gb\":" + WriteReal(result.promptDisk / 1e9, 4) + ",\"right\":" + std::to_string(result.promptRight) + ",\"guessed\":" + std::to_string(result.promptGuessed) + ",\"total\":" + WriteReal(result.promptSeconds, 5) + readParts + "}");
		if (knob("PARTS", 1) > 0) PrintLine("{\"event\":\"parts\",\"rounds\":" + std::to_string(result.rounds.size()) + ",\"hits\":" + std::to_string(cache.hits) + ",\"early\":" + std::to_string(cache.early) + ",\"misses\":" + std::to_string(cache.misses) + parts + ",\"unit\":\"ms_per_round\",\"decode_tokens\":" + std::to_string(result.tokens.empty() ? 0 : result.tokens.size() - 1) + ",\"total_seconds\":{" + totals + "}}");
		if (GetResources().open) PrintLine(WriteResources());
		if (GetExpertHomes().open) PrintLine(WriteExpertHomes());
		if (GetCardChoices().output.on) PrintLine(WriteCardChoices());
		uint32_t right = 0, guesses = 0;
		for (const PredictRound& round : result.rounds)
			right += round.accepted, guesses += round.guesses;
		result.promptSeconds += firstSeconds;
		PrintLine(std::string("{\"event\":\"end\",\"gpu_matrices\":") + std::to_string(g_residentMatrices-residentAtStart) + ",\"reason\":\"" + reason + "\",\"tokens\":" + std::to_string(result.tokens.size()) + ",\"read_seconds\":" + WriteReal(result.promptSeconds, 5) + ",\"seconds\":" + WriteReal(seconds, 5) + (learned.on ? ",\"reused\":" + std::to_string(reused) + ",\"guesses\":" + std::to_string(guesses) + ",\"right\":" + std::to_string(right) : "") + "}");
		// The answer is out: what it taught goes to the files now.
		if (pure)
		{
			if (toRead >= LEARN_LEAST)
			{
				learned.numbers.readSeconds += result.promptSeconds;
				learned.numbers.readTokens += toRead;
			}
			LearnPaths(learned, held, learnFrom);
			SavePlace(learned, run, held, origin, false);
			SavePaths(learned);
			if (!learned.problem.empty())
				std::cerr << "learned: " << learned.problem << std::endl;
		}
	}
	CloseExpertHomes();
	if (GetCardLink().open)
		std::cerr << "card: output products " << GetCardOutput().products << ", rows added again " << GetCardOutput().again << ", refused " << GetCardOutput().refused << "; linear products " << GetCardLinear().products << ", rows added again " << GetCardLinear().again << ", refused " << GetCardLinear().refused << "; experts from the card " << cache.fromCard << ", resident GPU matrices " << g_residentMatrices << ", whole reads " << cache.wholeLoads << ", pieces in " << GetCardStore().saves << ", out " << GetCardStore().loads << ", failed " << GetCardStore().failures << std::endl;
	return 0;
}
