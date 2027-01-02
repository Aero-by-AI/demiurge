#pragma once
// Rules on the Demiurge, word by word. StepRules is StepToken of the engine with three more things in the way: what leaves a layer is
// read for the signals, a push is added to what its experts wrote, and the experts of a skipped layer are not even calculated.
// Without rules it gives the bits of StepToken (test_signals asks for it).

#include "PulseDemiurge.h"
#include "Signals.h"

namespace Pulse
{
	struct RulesRun
	{
		SignalRun signals;
		Sockets sockets;       // What was already plugged and, after it, the pieces of the rules.
		std::vector<std::pair<size_t, size_t>> places; // Of each plug of the rules: rule, item.
		size_t first = 0;      // Of the plugs of the rules.
		uint32_t skipped = 0;  // Layers left without experts since the start.
	};

	inline bool CheckRulesModel(const ModelConfig& c, const Rules& rules, std::string& error)
	{
		if (!CheckRules(rules, error))
			return false;
		auto wrong = [&](uint32_t layer, const std::vector<float>* direction)
		{
			if (layer >= c.layers)
				error = "the model has no layer " + std::to_string(layer);
			else if (direction && direction->size() != c.hidden)
				error = "a direction of layer " + std::to_string(layer) + " was measured in another model";
			return !error.empty();
		};
		for (const Signal& signal : rules.signals)
			if (wrong(signal.layer, &signal.direction))
				return false;
		for (const Rule& rule : rules.list)
		{
			for (const auto& [piece, strength] : rule.scales)
				if (wrong(piece.layer, nullptr))
					return false;
				else if (piece.index >= CountPieces(c, GetAddressKind(piece.kind), piece.layer))
				{
					error = "the model has no " + WritePiece(piece);
					return false;
				}
			for (const Push& push : rule.pushes)
				if (wrong(push.layer, &push.direction))
					return false;
			for (uint32_t layer : rule.skips)
				if (wrong(layer, nullptr))
					return false;
			for (int32_t token : rule.stopWords)
				if ((uint32_t)token >= c.vocab)
				{
					error = "a word that the model does not have";
					return false;
				}
		}
		return true;
	}

	// base: what is already plugged, such as the pieces of the circuits that are always on. May be null.
	inline bool StartRules(RulesRun& run, const ModelConfig& c, const Rules& rules, const Sockets* base, std::string& error)
	{
		if (!CheckRulesModel(c, rules, error))
			return false;
		run = RulesRun{};
		StartSignals(run.signals, rules);
		if (base)
			run.sockets = *base;
		run.first = run.sockets.plugs.size();
		for (size_t r = 0; r < rules.list.size(); r++)
			for (size_t i = 0; i < rules.list[r].scales.size(); i++)
			{
				AddPlugs({ { rules.list[r].scales[i].first, 1 } }, 0, UINT32_MAX, run.sockets);
				run.places.push_back({ r, i });
			}
		return true;
	}

	inline void SetPlugs(RulesRun& run)
	{
		for (size_t i = 0; i < run.places.size(); i++)
			run.sockets.plugs[run.first + i].scale = run.signals.scales[run.places[i].first][run.places[i].second];
	}

	// The last word of the question and each one of the answer. The words before them are read by the engine, without the rules.
	inline bool StepRules(RulesRun& rules, RunState& run, int32_t token, std::vector<float>* logits, std::string& error)
	{
		const Model& model = *run.model;
		const ModelConfig& c = model.config;
		if (run.position >= run.maxContext)
		{
			error = "the context is full";
			return false;
		}
		if (token < 0 || (uint32_t)token >= c.vocab)
		{
			error = "token out of range";
			return false;
		}
		const Sockets* before = run.sockets;
		run.sockets = &rules.sockets;
		run.touched = true; // Some rule may have changed this word: no reading of it may be reused.
		BeginWord(rules.signals);
		SetPlugs(rules);
		std::vector<float> residual(GetWideDim(c)), mixed, inject, block;
		for (uint32_t s = 0; s < c.streams; s++)
			DecodeRow(model.embedding.type, GetWeightRow(model.embedding, 0, (uint64_t)token), c.hidden, residual.data() + (size_t)s * c.hidden);
		for (uint32_t i = 0; i < c.layers; i++)
		{
			const LayerWeights& layer = model.layers[i];
			if ((int32_t)i == c.pleLayer && !AddPle(run, layer, token, residual, error))
			{
				run.sockets = before;
				return false;
			}
			MixStreams(run, layer.attnMix, residual, mixed, &inject);
			TraceReals(run, "attn_mixed", (int)i, mixed);
			if (layer.linear)
				RunLinearAttention(run, layer, run.linear[i], mixed, block);
			else
				RunAttention(run, layer, run.attention[i], mixed, block);
			AddToStreams(c, residual, block, inject);

			MixStreams(run, layer.ffnMix, residual, mixed, &inject);
			TraceReals(run, "ffn_mixed", (int)i, mixed);
			if (SkipsLayer(rules.signals, i))
			{
				block.assign(c.hidden, 0.0f);
				rules.skipped++;
			}
			else
				RunExperts(run, layer, mixed, block);
			AddPushes(rules.signals, i, mixed, block);
			AddToStreams(c, residual, block, inject);
			TraceReals(run, "res_layer", (int)i, residual);
			if (NeedsLayer(*rules.signals.rules, i))
			{
				std::vector<float> leaving(c.hidden, 0.0f);
				for (size_t k = 0; k < residual.size(); k++)
					leaving[k % c.hidden] += residual[k];
				ReadLayer(rules.signals, i, leaving);
				SetPlugs(rules);
			}
		}
		if (logits)
		{
			MixStreams(run, model.headMix, residual, mixed, nullptr);
			logits->resize(c.vocab);
			RunMatVec(run.storage, model.output, 0, mixed.data(), logits->data());
		}
		run.position++;
		run.sockets = before;
		return true;
	}

	// The answer, always with the first choice, up to `words` words or to the `stop` one. `run` was stopped before the last word of the question.
	inline bool AnswerWithRules(RulesRun& rules, RunState& run, const Tokens& question, uint32_t words, int32_t stop, Tokens& answer, std::string& error)
	{
		if (question.empty())
		{
			error = "there is no question";
			return false;
		}
		for (int32_t word : question)
			HearWord(rules.signals, word);
		answer.clear();
		std::vector<float> logits;
		int32_t token = question.back();
		while (answer.size() < words && (answer.empty() || token != stop))
		{
			if (!StepRules(rules, run, token, &logits, error))
				return false;
			token = TakeWord(rules.signals, (int32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin()));
			answer.push_back(token);
		}
		return true;
	}

	// ---- circuits with rules, in and out

	struct LiveRules
	{
		std::vector<RuledCircuit> circuits; // The ones that are in and have rules.
		Rules all;                          // Of all of them. It changes only between two answers.
	};

	inline void RefreshRules(LiveRules& live)
	{
		live.all = Rules{};
		for (const RuledCircuit& ruled : live.circuits)
			AddRules(live.all, ruled.rules);
	}

	inline bool InjectRuled(Live& live, LiveRules& rules, const RuledCircuit& ruled, std::string& error)
	{
		const std::string& name = ruled.circuit.name;
		if (!CheckRuled(ruled, error) || !CheckRulesModel(live.model->config, ruled.rules, error))
			return false;
		if (std::any_of(live.circuits.begin(), live.circuits.end(), [&](const Circuit& circuit) { return circuit.name == name; })
			|| std::any_of(rules.circuits.begin(), rules.circuits.end(), [&](const RuledCircuit& other) { return other.circuit.name == name; }))
		{
			error = name + " is already in";
			return false;
		}
		if (!HasOnlyRules(ruled.circuit) && !InjectCircuit(live, ruled.circuit, error))
			return false;
		if (!ruled.rules.list.empty())
			rules.circuits.push_back(ruled);
		RefreshRules(rules);
		return true;
	}

	inline bool EjectRuled(Live& live, LiveRules& rules, const std::string& name)
	{
		size_t before = rules.circuits.size();
		rules.circuits.erase(std::remove_if(rules.circuits.begin(), rules.circuits.end(), [&](const RuledCircuit& ruled) { return ruled.circuit.name == name; }), rules.circuits.end());
		RefreshRules(rules);
		return EjectCircuit(live, name) || rules.circuits.size() != before;
	}

	// Reads the question up to its last word, which is the first one of StepRules. last: what only acts on that word, or null.
	inline bool OpenRuled(Live& live, const LiveRules& rules, Storage storage, const Tokens& question, uint32_t words, const Circuit* last, RulesRun& run, RunState& state, std::string& error)
	{
		if (question.empty())
		{
			error = "there is no question";
			return false;
		}
		const ModelConfig& c = live.model->config;
		StartRun(state, *live.model, storage, (uint32_t)question.size() + words);
		ConnectRun(live, state);
		for (size_t t = 0; t + 1 < question.size(); t++)
			if (!StepToken(state, question[t], nullptr, nullptr, error))
				return false;
		Sockets sockets = live.sockets;
		if (last && !ListActions(*last).empty() && !ConnectCircuit(c, *last, state.position, sockets, error, true))
			return false;
		return StartRules(run, c, rules.all, &sockets, error);
	}

	// The answers to keep, without the circuit and with all of it. At the end it is out, also after an error.
	// Without it, but with the matrices that it changes already in 32 bits: see ProveCircuit.
	inline bool KeepRuled(DemiurgeEngine& engine, LiveRules& rules, const RuledCircuit& ruled, std::vector<AnswerReport>& kept, std::string& error)
	{
		const Circuit& circuit = ruled.circuit;
		kept.assign(circuit.kept.size(), AnswerReport{});
		auto readAll = [&](Tokens AnswerReport::*side, const Circuit* last)
		{
			for (size_t i = 0; i < kept.size(); i++)
			{
				RulesRun run;
				RunState state;
				if (!OpenRuled(engine.live, rules, engine.storage, circuit.kept[i].question, circuit.kept[i].words, last, run, state, error)
					|| !AnswerWithRules(run, state, circuit.kept[i].question, circuit.kept[i].words, circuit.stop, kept[i].*side, error))
					return false;
			}
			return true;
		};
		bool still = !circuit.distortions.empty() && !kept.empty();
		if (still && !InjectStill(engine.live, circuit, error))
			return false;
		bool read = readAll(&AnswerReport::before, nullptr);
		if (still)
			EjectCircuit(engine.live, circuit.name);
		if (!read || !InjectRuled(engine.live, rules, ruled, error))
			return false;
		bool good = readAll(&AnswerReport::after, &circuit);
		EjectRuled(engine.live, rules, circuit.name);
		for (AnswerReport& now : kept)
			if (now.before != now.after)
				now.changedAt = (int32_t)(std::mismatch(now.before.begin(), now.before.end(), now.after.begin(), now.after.end()).first - now.before.begin());
		return good;
	}
}
