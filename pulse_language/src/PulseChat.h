#pragma once
// Circuits of Pulse in a conversation: they go in and out by name between two answers, and the conversation goes on.
// What was read before a circuit came in, or while it was in, stays as it was read.
// The rules run on the fast blocks of the engine (RunBlock), by the calls it already makes at each layer: the same words as StepRules.

#include <fstream>
#include <map>

#include "../../direct_query/src/ModelMark.h"
#include "../../direct_query/src/Predict.h"
#include "Judged.h"
#include "SignalsDemiurge.h"

namespace Pulse
{
	struct ChatCircuits
	{
		Live live;
		LiveRules rules;
		std::vector<std::string> names; // In the order they came in.
		std::map<std::string, std::string> doubts; // Of each one, why it does not count as proven. Empty: it was proved in this model, as it is.
		Sockets sockets;                // All that is plugged for one answer.
	};

	inline std::string GetModelName(const Model& model) { return model.file.shards.empty() ? "" : std::filesystem::path(model.file.shards[0].path).filename().string(); }

	// The other circuits that also change what this one reads in some layer: one may give back part of what the other took out.
	inline std::vector<std::string> ListSharing(const Live& live, const std::string& name)
	{
		std::vector<std::string> sharing;
		auto reads = [](const Distortion& a, const Distortion& b) { return a.layer == b.layer && a.read.empty() && b.read.empty() && (a.matrix == b.matrix || a.matrix == MATRIX_ALL || b.matrix == MATRIX_ALL); };
		for (const Circuit& mine : live.circuits)
			for (const Circuit& its : live.circuits)
				if (mine.name == name && its.name != name && std::any_of(mine.distortions.begin(), mine.distortions.end(), [&](const Distortion& a) { return std::any_of(its.distortions.begin(), its.distortions.end(), [&](const Distortion& b) { return reads(a, b); }); }))
					sharing.push_back(its.name);
		return sharing;
	}

	// All the circuits of the file, or none of them. One without a proof goes in too, and `doubts` says it. mine, told: of CheckMark.
	inline bool InjectFile(ChatCircuits& chat, const std::string& file, const ModelMark* mine, std::string& told, std::string& error)
	{
		error.clear();
		std::ifstream in(file);
		std::vector<RuledCircuit> read;
		if (!in)
			error = "cannot open " + file;
		if (!in || !ReadRuledCircuits(in, read, error))
			return false;
		in.clear();
		in.seekg(0);
		if (!CheckMark(in, file, mine, told, error))
			return false;
		if (read.empty())
		{
			error = "no circuit in " + file;
			return false;
		}
		size_t before = chat.names.size();
		const std::vector<Judged> judged = ReadJudged(file);
		for (const RuledCircuit& ruled : read)
		{
			if (InjectRuled(chat.live, chat.rules, ruled, error))
			{
				chat.names.push_back(ruled.circuit.name);
				chat.doubts[ruled.circuit.name] = FindDoubt(judged, ruled, GetModelName(*chat.live.model));
				continue;
			}
			for (; chat.names.size() > before; chat.names.pop_back())
				EjectRuled(chat.live, chat.rules, chat.names.back());
			return false;
		}
		return true;
	}

	// No name: all of them.
	inline bool EjectNamed(ChatCircuits& chat, const std::string& name, std::string& error)
	{
		if (!name.empty() && std::find(chat.names.begin(), chat.names.end(), name) == chat.names.end())
		{
			error = name + " is not in";
			return false;
		}
		for (const std::string& each : std::vector<std::string>(chat.names))
			if (name.empty() || each == name)
			{
				EjectRuled(chat.live, chat.rules, each);
				std::erase(chat.names, each);
			}
		return true;
	}

	// base: what the chat itself has plugged. last: the position of the last word of the question.
	inline bool PlugAnswer(ChatCircuits& chat, const Sockets& base, uint32_t last, std::string& error)
	{
		chat.sockets = base;
		chat.sockets.plugs.insert(chat.sockets.plugs.end(), chat.live.sockets.plugs.begin(), chat.live.sockets.plugs.end());
		for (const Circuit& circuit : chat.live.circuits)
			if (!ListActions(circuit).empty() && !ConnectCircuit(chat.live.model->config, circuit, last, chat.sockets, error, true))
				return false;
		return true;
	}

	// The calls of a block of one word: signals after each layer, pushes and skips after its experts.
	inline void HookRules(RulesRun& rules, BlockWork& work)
	{
		work.expertsDone = [&](uint32_t layer, const std::vector<uint32_t>&, const std::vector<float>&, const std::vector<float>&)
		{
			if (SkipsLayer(rules.signals, layer))
			{
				std::fill(work.block.begin(), work.block.end(), 0.0f);
				rules.skipped++;
			}
			AddPushes(rules.signals, layer, work.mixed, work.block);
		};
		work.layerDone = [&](uint32_t layers)
		{
			if (!NeedsLayer(*rules.signals.rules, layers - 1))
				return;
			std::vector<float> leaving(work.config->hidden, 0.0f);
			for (size_t k = 0; k < work.residual.size(); k++)
				leaving[k % leaving.size()] += work.residual[k];
			ReadLayer(rules.signals, layers - 1, leaving);
			SetPlugs(rules);
		};
	}

	// RunPredict of a conversation, with the rules that are in. whole: all its tokens. fresh: the ones that `run` has not read.
	// The rules start again at each answer. At the end `run` holds all but the last word written, as after RunPredict.
	inline bool PredictWithRules(ChatCircuits& chat, RunState& run, const Tokens& whole, const Tokens& fresh, const PredictOptions& options, PredictResult& result, std::string& error, const std::function<void(const PredictRound&)>& progress, const std::function<void(uint32_t)>& reading, const std::function<void()>& firstToken = nullptr)
	{
		const ModelConfig& c = run.model->config;
		double begin = GetSeconds();
		RulesRun rules;
		if (!StartRules(rules, c, chat.rules.all, &chat.sockets, error))
			return false;
		if (fresh.size() > 1)
		{
			PredictOptions read = options;
			PredictResult unused; // The word it makes was not run, and is not kept.
			read.generate = 1;
			if (!RunPredict(run, Tokens(fresh.begin(), fresh.end() - 1), read, nullptr, unused, error, nullptr, reading))
				return false;
		}
		for (int32_t word : whole)
			HearWord(rules.signals, word);

		struct Borrowed // Also when `progress` leaves in the middle.
		{
			RunState& run;
			const Sockets* before;
			~Borrowed() { run.sockets = before; }
		} borrowed{ run, run.sockets };
		run.sockets = &rules.sockets;
		run.touched = true;
		result = PredictResult{};
		std::vector<uint32_t> asked((size_t)c.layers * c.experts, 0);
		std::vector<float> logits;
		BlockWork work;
		work.asked = &asked;
		HookRules(rules, work);
		int32_t token = fresh.back();
		while (result.tokens.empty() || (!result.stopped && result.finite && result.tokens.size() < options.generate))
		{
			PredictRound round;
			double start = GetSeconds();
			BeginWord(rules.signals);
			SetPlugs(rules);
			if (!RunBlock(run, work, &token, 1, 0, &logits, nullptr, nullptr, error))
				return false;
			result.finite = std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); });
			token = TakeWord(rules.signals, FindBest(logits.data(), c.vocab));
			result.tokens.push_back(token);
			result.stopped = std::find(options.stops.begin(), options.stops.end(), token) != options.stops.end();
			if (result.tokens.size() == 1)
			{
				result.promptSeconds = GetSeconds() - begin;
				if (firstToken && result.finite)
					firstToken();
				continue;
			}
			round.seconds = GetSeconds() - start;
			if (progress)
				progress(round);
		}
		return true;
	}
}
