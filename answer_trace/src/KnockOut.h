#pragma once
// Takes the write of chosen pieces out of one word and lets everything after it
// react: norms, gates, routes and attention are all free. This is the test of the
// two traces, and the only part that sees a piece that acted by opening a gate.
//
// An expert taken out is not replaced, and the shares of the others stay.
// amount: 1 takes the write out, 0 leaves it, 2 turns it against itself.

#include <random>

#include "PathTrace.h"

struct Knock
{
	PieceKind kind = PIECE_ENTRY;
	int layer = -1;
	uint32_t index = 0;
	double amount = 1;
};

struct KnockResult
{
	double margin = 0;
	uint32_t winner = 0;
	uint32_t routeChanges = 0; // Experts chosen now that the untouched run did not choose.
	uint32_t absent = 0;       // Experts to take out that the altered route no longer calls.
};

// The knocks of heads and experts as plugs of this word only: the engine takes them out in its own sum.
inline Sockets MakeSockets(const std::vector<Knock>& knocks, uint32_t position)
{
	Sockets sockets;
	for (const Knock& knock : knocks)
	{
		if (knock.kind == PIECE_ENTRY || knock.kind == PIECE_PLE)
			continue;
		Plug plug;
		plug.kind = knock.kind == PIECE_EXPERT ? ADDRESS_EXPERT : knock.kind == PIECE_SHARED ? ADDRESS_SHARED : ADDRESS_HEAD;
		plug.layer = (uint32_t)knock.layer;
		plug.index = knock.kind == PIECE_SHARED ? 0 : knock.index;
		plug.action = PLUG_SCALE;
		plug.scale = (float)(1 - knock.amount);
		plug.from = position;
		plug.to = position + 1;
		sockets.plugs.push_back(plug);
	}
	return sockets;
}

// StepToken with some writes taken out.
// before: null, and run goes on from its own state, through all the layers; or the
// state before this word, and the layers under the first knock are not run: they
// did not change. Then run is only scratch, good for the next call too.
// base: the record of the same word in the untouched run.
inline bool StepWithout(RunState& run, const RunState* before, const WordRecord& base, const std::vector<Knock>& knocks, std::vector<float>* logits, std::vector<float>* wideOut, KnockResult& result, std::string& error)
{
	const Model& model = *run.model;
	const ModelConfig& c = model.config;
	std::vector<float> residual = base.entry, mixed, inject, block;
	uint32_t first = before ? c.layers : 0;
	for (const Knock& knock : knocks)
	{
		first = std::min(first, (uint32_t)std::max(knock.layer, 0));
		if (knock.kind == PIECE_ENTRY)
			for (float& value : residual)
				value = (float)(value - knock.amount * value);
	}
	first = std::min(first, c.layers - 1);
	if (before)
	{
		run.position = before->position;
		run.ngram = before->ngram;
		run.pleNext = before->pleNext;
		if ((int32_t)first <= c.pleLayer)
			run.pleHistory = before->pleHistory;
	}
	if (first > 0)
		residual.assign(base.layers[first].before, base.layers[first].before + residual.size());

	StepTrace route;
	Sockets sockets = MakeSockets(knocks, run.position);
	const Sockets* others = run.sockets;
	run.sockets = &sockets;
	run.trace = &route;
	run.probe = nullptr;
	for (uint32_t i = first; i < c.layers; i++)
	{
		const LayerWeights& layer = model.layers[i];
		if (before)
		{
			run.linear[i] = before->linear[i];
			run.attention[i] = before->attention[i];
		}
		if ((int32_t)i == c.pleLayer)
		{
			std::vector<float> met = residual;
			if (!AddPle(run, layer, base.token, residual, error))
			{
				run.sockets = others;
				return false;
			}
			for (const Knock& knock : knocks)
				if (knock.kind == PIECE_PLE)
					for (size_t k = 0; k < met.size(); k++)
						residual[k] = (float)(residual[k] - knock.amount * ((double)residual[k] - met[k]));
		}
		MixStreams(run, layer.attnMix, residual, mixed, &inject);
		if (layer.linear)
			RunLinearAttention(run, layer, run.linear[i], mixed, block);
		else
			RunAttention(run, layer, run.attention[i], mixed, block);
		AddToStreams(c, residual, block, inject);

		MixStreams(run, layer.ffnMix, residual, mixed, &inject);
		route = StepTrace{};
		RunExperts(run, layer, mixed, block);
		std::vector<uint32_t> chosen(route.values.begin(), route.values.end()); // The only mark it leaves.
		for (uint32_t expert : chosen)
			result.routeChanges += std::find(base.layers[i].chosen.begin(), base.layers[i].chosen.end(), expert) == base.layers[i].chosen.end();
		for (const Knock& knock : knocks)
			result.absent += knock.kind == PIECE_EXPERT && knock.layer == (int)i && std::find(chosen.begin(), chosen.end(), knock.index) == chosen.end();
		AddToStreams(c, residual, block, inject);
	}
	run.trace = nullptr;
	run.sockets = others;
	run.touched = run.touched || std::any_of(knocks.begin(), knocks.end(), [](const Knock& knock) { return knock.amount != 0; });
	run.position++;
	if (logits)
	{
		MixStreams(run, model.headMix, residual, mixed, nullptr);
		logits->resize(c.vocab);
		RunMatVec(run.storage, model.output, 0, mixed.data(), logits->data());
	}
	if (wideOut)
		*wideOut = residual;
	return true;
}

// One piece as the lists see it.
struct Candidate
{
	PieceKind kind = PIECE_ENTRY;
	int layer = -1;
	uint32_t word = 0;
	uint32_t index = 0;
	double size = 0;
	double score = 0; // What the list ranks by.
};

struct Draw
{
	std::vector<Candidate> pieces;
	uint32_t farSizes = 0; // Pieces without three others of their kind and layers between half and twice their size.
	uint32_t missing = 0;  // Pieces without any other to draw.
};

inline bool IsSamePiece(const Candidate& a, const Candidate& b)
{
	return a.kind == b.kind && a.layer == b.layer && a.word == b.word && a.index == b.index;
}

inline std::vector<Candidate> TakeLargest(std::vector<Candidate> pool, size_t count)
{
	std::stable_sort(pool.begin(), pool.end(), [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
	pool.resize(std::min(pool.size(), count));
	while (!pool.empty() && pool.back().score <= 0) // A push towards B is not a push towards A.
		pool.pop_back();
	return pool;
}

// For each chosen piece another one of the same kind, of the same quarter of the
// layers and of about its size, never one of the chosen.
inline Draw DrawLike(const std::vector<Candidate>& chosen, const std::vector<Candidate>& pool, uint32_t layers, std::mt19937& random)
{
	Draw draw;
	auto isIn = [](const std::vector<Candidate>& list, const Candidate& piece)
	{
		return std::any_of(list.begin(), list.end(), [&](const Candidate& other) { return IsSamePiece(piece, other); });
	};
	for (const Candidate& piece : chosen)
	{
		std::vector<Candidate> like;
		for (const Candidate& other : pool)
			if (other.kind == piece.kind && (uint32_t)other.layer * 4 / layers == (uint32_t)piece.layer * 4 / layers && other.size > 0 && !isIn(chosen, other) && !isIn(draw.pieces, other))
				like.push_back(other);
		if (like.empty())
		{
			draw.missing++;
			continue;
		}
		auto getDistance = [&](const Candidate& other) { return std::fabs(std::log(other.size / piece.size)); };
		std::stable_sort(like.begin(), like.end(), [&](const Candidate& a, const Candidate& b) { return getDistance(a) < getDistance(b); });
		size_t near = (size_t)std::count_if(like.begin(), like.end(), [&](const Candidate& other) { return getDistance(other) <= std::log(2.0); });
		draw.farSizes += near < 3;
		like.resize(std::min(like.size(), std::max(near, (size_t)3)));
		draw.pieces.push_back(like[random() % like.size()]);
	}
	return draw;
}
