#pragma once
// Pulse on the Demiurge: the proofs run on the last word, and a proven circuit goes in by the sockets.
// The distortions go into a copy of the matrices, in the memory, that the model uses while the circuit is in. The file is only read.

#include <list>

#include "Pulse.h"

#include "../../answer_trace/src/KnockTest.h"
#include "../../direct_query/src/PieceMap.h"

namespace Pulse
{
	// One text, read once, stopped before its last word.
	struct DemiurgeText
	{
		const Model* model = nullptr;
		RunState before;
		std::vector<WordRecord> words;
		KnockWork work;
		std::vector<Action> always;  // Of the circuits that are in.
		std::vector<Candidate> pool; // Every piece that acted on the last word.
		uint32_t answer = 0, runnerUp = 0;
		double margin = 0; // Between the two words read: these, or the ones the circuit asks for.
	};

	// A model with circuits inside. They go in and out in any order; with none, it is the model that was opened, bit by bit.
	struct Live
	{
		struct Changed
		{
			uint32_t layer = 0;
			Matrix matrix = MATRIX_ALL;
			WeightView original;
			std::vector<float> room; // The distorted matrix, in 32 bits.
		};
		Model* model = nullptr;
		std::vector<Circuit> circuits;
		std::list<Changed> changed;
		Sockets sockets; // The pieces changed in every word.
		std::string still; // The circuit of this name has its matrices in 32 bits and changes nothing.
	};

	struct DemiurgeEngine
	{
		using Text = DemiurgeText;
		Live live;
		Storage storage = STORAGE_DECODE;
	};

	inline WeightView* GetMatrix(LayerWeights& layer, Matrix matrix)
	{
		if (matrix == MATRIX_SHARED)
			return &layer.sharedDown;
		if (layer.linear != (matrix == MATRIX_MEMORY))
			return nullptr;
		return layer.linear ? &layer.ssmOut : &layer.attnOut;
	}

	inline AddressKind GetAddressKind(PieceKind kind)
	{
		return kind == PIECE_HEAD ? ADDRESS_HEAD : kind == PIECE_EXPERT ? ADDRESS_EXPERT : ADDRESS_SHARED;
	}

	inline ::PieceKind GetTraceKind(const ModelConfig& c, const Piece& piece)
	{
		if (piece.kind == PIECE_HEAD)
			return IsLinearLayer(c, piece.layer) ? ::PIECE_LINEAR_HEAD : ::PIECE_ATTENTION_HEAD;
		return piece.kind == PIECE_EXPERT ? ::PIECE_EXPERT : ::PIECE_SHARED;
	}

	inline Piece GetPiece(const Candidate& candidate)
	{
		PieceKind kind = candidate.kind == ::PIECE_EXPERT ? PIECE_EXPERT : candidate.kind == ::PIECE_SHARED ? PIECE_SHARED : PIECE_HEAD;
		return { kind, (uint32_t)candidate.layer, candidate.index };
	}

	// Does the model have these pieces?
	inline bool CheckPieces(const ModelConfig& c, const Circuit& circuit, std::string& error)
	{
		std::vector<Action> all = ListActions(circuit);
		all.insert(all.end(), circuit.always.begin(), circuit.always.end());
		for (const Action& action : all)
			if (action.piece.layer >= c.layers || action.piece.index >= CountPieces(c, GetAddressKind(action.piece.kind), action.piece.layer))
			{
				error = circuit.name + ": the model has no " + WritePiece(action.piece);
				return false;
			}
		return true;
	}

	inline bool CheckDistortions(Model& model, const Circuit& circuit, std::string& error)
	{
		const ModelConfig& c = model.config;
		for (const Distortion& d : circuit.distortions)
		{
			WeightView* w = d.layer < c.layers && d.matrix != MATRIX_ALL ? GetMatrix(model.layers[d.layer], d.matrix) : nullptr;
			if (d.layer >= c.layers || d.up.size() != (size_t)d.rank * c.hidden || (!d.from.empty() && d.from.size() != d.up.size()) || (d.matrix != MATRIX_ALL && !w) || (!d.read.empty() && d.read.size() != d.rank * w->cols))
			{
				error = circuit.name + ": the distortion of layer " + std::to_string(d.layer) + " " + MATRIX_NAMES[d.matrix] + " is not of this model";
				return false;
			}
		}
		return true;
	}

	// From the word `from` up to the one before `to`.
	inline void AddPlugs(const std::vector<Action>& actions, uint32_t from, uint32_t to, Sockets& sockets)
	{
		for (const Action& action : actions)
		{
			Plug plug;
			plug.kind = GetAddressKind(action.piece.kind);
			plug.layer = action.piece.layer;
			plug.index = action.piece.index;
			plug.action = PLUG_SCALE;
			plug.scale = action.strength;
			plug.from = from;
			plug.to = to;
			sockets.plugs.push_back(plug);
		}
	}

	inline void DistortMatrix(const Distortion& d, uint64_t rows, uint64_t cols, std::vector<float>& matrix)
	{
		std::vector<double> along(cols);
		for (uint32_t k = 0; k < d.rank; k++)
		{
			const float* up = d.up.data() + (size_t)k * rows;
			double strength = d.strength;
			if (d.read.empty())
			{
				const float* from = d.from.empty() ? up : d.from.data() + (size_t)k * rows;
				strength = d.from.empty() ? -strength : strength;
				std::fill(along.begin(), along.end(), 0.0);
				for (uint64_t r = 0; r < rows; r++)
					for (uint64_t i = 0; i < cols; i++)
						along[i] += (double)from[r] * matrix[r * cols + i];
			}
			else
				std::copy_n(d.read.begin() + (long)(k * cols), cols, along.begin());
			#pragma omp parallel for schedule(static)
			for (int64_t r = 0; r < (int64_t)rows; r++)
				for (uint64_t i = 0; i < cols; i++)
					matrix[(size_t)r * cols + i] = (float)(matrix[(size_t)r * cols + i] + strength * up[r] * along[i]);
		}
	}

	// Puts back every matrix and makes again the ones that some circuit distorts, always from the file.
	inline void RefreshLive(Live& live)
	{
		for (Live::Changed& changed : live.changed)
			*GetMatrix(live.model->layers[changed.layer], changed.matrix) = changed.original;
		live.changed.clear();
		live.sockets.plugs.clear();
		for (const Circuit& circuit : live.circuits)
		{
			for (const Distortion& d : circuit.distortions)
				for (Matrix matrix : { MATRIX_ATTENTION, MATRIX_MEMORY, MATRIX_SHARED })
				{
					WeightView* w = d.matrix == MATRIX_ALL || d.matrix == matrix ? GetMatrix(live.model->layers[d.layer], matrix) : nullptr;
					if (!w)
						continue;
					auto found = std::find_if(live.changed.begin(), live.changed.end(), [&](const Live::Changed& changed) { return changed.layer == d.layer && changed.matrix == matrix; });
					if (found == live.changed.end())
					{
						found = live.changed.insert(live.changed.end(), { d.layer, matrix, *w, std::vector<float>((size_t)(w->rows * w->cols)) });
						for (uint64_t r = 0; r < w->rows; r++)
							DecodeRow(w->type, GetWeightRow(*w, 0, r), w->cols, found->room.data() + r * w->cols);
						w->data = (const uint8_t*)found->room.data();
						w->type = TYPE_F32;
						w->rowBytes = w->cols * sizeof(float);
					}
					if (circuit.name != live.still)
						DistortMatrix(d, w->rows, w->cols, found->room);
				}
			if (circuit.name != live.still)
				AddPlugs(circuit.always, 0, UINT32_MAX, live.sockets);
		}
	}

	inline bool InjectCircuit(Live& live, const Circuit& circuit, std::string& error)
	{
		if (!CheckCircuit(circuit, error) || !CheckPieces(live.model->config, circuit, error) || !CheckDistortions(*live.model, circuit, error))
			return false;
		for (const Circuit& other : live.circuits)
		{
			if (other.name == circuit.name)
				error = circuit.name + " is already in";
			for (const Action& mine : circuit.always)
				for (const Action& its : other.always)
					if (mine.piece == its.piece)
						error = circuit.name + ": " + other.name + " already changes " + WritePiece(mine.piece);
		}
		if (!error.empty())
			return false;
		live.circuits.push_back(circuit);
		RefreshLive(live);
		return true;
	}

	inline bool EjectCircuit(Live& live, const std::string& name)
	{
		size_t before = live.circuits.size();
		if (live.still == name)
			live.still.clear();
		live.circuits.erase(std::remove_if(live.circuits.begin(), live.circuits.end(), [&](const Circuit& circuit) { return circuit.name == name; }), live.circuits.end());
		RefreshLive(live);
		return live.circuits.size() != before;
	}

	// A conversation with the circuits. What was read before they came in or out stays as it was read.
	inline void ConnectRun(Live& live, RunState& run)
	{
		run.sockets = &live.sockets;
		run.touched = true; // Its words are not those of the model alone: no reading of it may be reused.
	}

	inline bool TurnOn(DemiurgeEngine& engine, const Circuit& circuit, std::string& error) { return InjectCircuit(engine.live, circuit, error); }

	inline bool InjectStill(Live& live, const Circuit& circuit, std::string& error)
	{
		live.still = circuit.name;
		if (InjectCircuit(live, circuit, error))
			return true;
		live.still.clear();
		return false;
	}

	inline bool TurnOnStill(DemiurgeEngine& engine, const Circuit& circuit, std::string& error) { return InjectStill(engine.live, circuit, error); }

	inline void TurnOff(DemiurgeEngine& engine)
	{
		engine.live.still.clear();
		engine.live.circuits.pop_back();
		RefreshLive(engine.live);
	}

	inline bool OpenText(DemiurgeEngine& engine, const Tokens& tokens, const std::vector<int32_t>& between, DemiurgeText& text, std::string& error)
	{
		const Model& model = *engine.live.model;
		auto isWord = [&](int32_t token) { return token >= 0 && (uint32_t)token < model.config.vocab; };
		if (tokens.empty() || !std::all_of(tokens.begin(), tokens.end(), isWord) || !std::all_of(between.begin(), between.end(), isWord))
		{
			error = tokens.empty() ? "no words" : "a word that the model does not have";
			return false;
		}
		text.model = &model;
		text.always.clear();
		for (const Circuit& circuit : engine.live.circuits)
			if (circuit.name != engine.live.still)
				text.always.insert(text.always.end(), circuit.always.begin(), circuit.always.end());
		text.words.assign(tokens.size(), WordRecord{});
		std::vector<float> logits, residual;
		RunState run;
		StartRun(run, model, engine.storage, (uint32_t)tokens.size());
		if (!text.always.empty())
			ConnectRun(engine.live, run);
		for (size_t t = 0; t < tokens.size(); t++)
		{
			bool last = t + 1 == tokens.size();
			run.trace = nullptr;
			run.probe = nullptr;
			if (last)
				text.before = run;
			text.words[t].probe.layers.resize(model.config.layers);
			run.trace = &text.words[t].step;
			run.probe = &text.words[t].probe;
			if (!StepToken(run, tokens[t], last ? &logits : nullptr, last ? &residual : nullptr, error))
				return false;
			IndexWord(text.words[t], model, tokens[t]);
		}
		text.answer = (uint32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
		text.runnerUp = text.answer == 0 ? 1 : 0;
		for (uint32_t i = 0; i < logits.size(); i++)
			if (i != text.answer && logits[i] > logits[text.runnerUp])
				text.runnerUp = i;
		text.work.a = between.empty() ? text.answer : (uint32_t)between[0];
		text.work.b = between.empty() ? text.runnerUp : (uint32_t)between[1];
		text.margin = (double)logits[text.work.a] - (double)logits[text.work.b];

		AnswerTrace trace; // Only for the size of what each piece wrote.
		if (!TraceAnswer(trace, run, tokens.back(), residual, logits, text.answer, text.runnerUp, nullptr, error))
			return false;
		text.pool.clear();
		for (const ::Piece& piece : trace.pieces)
			if (piece.kind != PIECE_ENTRY && piece.kind != PIECE_PLE)
				text.pool.push_back({ piece.kind, piece.layer, 0, piece.index, piece.size, 0 });
		text.work.before = &text.before;
		text.work.scratch = text.before;
		text.work.word = &text.words.back();
		return true;
	}

	inline const Candidate* FindCandidate(const DemiurgeText& text, const Piece& piece)
	{
		for (const Candidate& candidate : text.pool)
			if (GetPiece(candidate) == piece)
				return &candidate;
		return nullptr;
	}

	inline int32_t GetFirstWord(const DemiurgeText& text) { return (int32_t)text.answer; }

	inline double GetPieceSize(DemiurgeText& text, const Piece& piece)
	{
		const Candidate* candidate = FindCandidate(text, piece);
		return candidate ? candidate->size : 0;
	}

	inline bool ReadMargin(DemiurgeText& text, const std::vector<Action>& actions, double& margin, std::string& error)
	{
		std::vector<Knock> knocks;
		std::vector<Action> all = text.always; // The engine only plugs what comes in this call.
		all.insert(all.end(), actions.begin(), actions.end());
		for (const Action& action : all)
			knocks.push_back({ GetTraceKind(text.model->config, action.piece), (int)action.piece.layer, action.piece.index, 1 - (double)action.strength });
		KnockResult result;
		if (!KnockLast(text.work, knocks, result, error))
			return false;
		margin = result.margin;
		return true;
	}

	// Of the same kind, of the same quarter of the layers and of about the same size, in no use by the circuit.
	inline bool DrawPieces(DemiurgeText& text, const Group& group, const std::vector<Action>& rest, std::mt19937& random, Group& drawn)
	{
		std::vector<Candidate> chosen, pool;
		for (const Piece& piece : group)
			chosen.push_back(*FindCandidate(text, piece));
		for (const Candidate& candidate : text.pool)
			if (std::none_of(rest.begin(), rest.end(), [&](const Action& action) { return action.piece == GetPiece(candidate); })
				&& std::none_of(text.always.begin(), text.always.end(), [&](const Action& action) { return action.piece == GetPiece(candidate); }))
				pool.push_back(candidate);
		Draw draw = DrawLike(chosen, pool, text.model->config.layers, random);
		drawn.clear();
		for (const Candidate& candidate : draw.pieces)
			drawn.push_back(GetPiece(candidate));
		return draw.missing == 0;
	}

	// The answer word by word, always the first choice, with the actions on the last word of the question.
	inline bool ReadAnswer(DemiurgeText& text, const std::vector<Action>& actions, uint32_t words, int32_t stop, Tokens& answer, std::string& error)
	{
		Sockets sockets;
		AddPlugs(text.always, 0, UINT32_MAX, sockets);
		AddPlugs(actions, text.before.position, text.before.position + 1, sockets);
		RunState run = text.before;
		run.sockets = &sockets;
		run.maxContext = run.position + words;
		answer.clear();
		std::vector<float> logits;
		int32_t token = text.words.back().token;
		while (answer.size() < words && (answer.empty() || token != stop))
		{
			if (!StepToken(run, token, &logits, nullptr, error))
				return false;
			token = (int32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
			answer.push_back(token);
		}
		return true;
	}

	// The circuit as plugs of the word at `position`. trial: also one that was not proven.
	inline bool ConnectCircuit(const ModelConfig& c, const Circuit& circuit, uint32_t position, Sockets& sockets, std::string& error, bool trial = false)
	{
		if (!CheckCircuit(circuit, error) || !CheckPieces(c, circuit, error))
			return false;
		if (!circuit.proven && !trial)
		{
			error = circuit.name + " was not proven";
			return false;
		}
		AddPlugs(ListActions(circuit), position, position + 1, sockets);
		return true;
	}
}
