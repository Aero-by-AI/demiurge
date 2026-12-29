#pragma once
// Tests of the last word: a list of pieces together, each alone, each alone with the push of all of them,
// and draws of the same kind. One printed line per test.

#include "KnockOut.h"

struct KnockWork
{
	const RunState* before = nullptr;
	RunState scratch;
	const WordRecord* word = nullptr;
	uint32_t a = 0, b = 0;
};

inline void ReadScores(KnockResult& result, const std::vector<float>& logits, uint32_t a, uint32_t b)
{
	result.margin = (double)logits[a] - (double)logits[b];
	result.winner = (uint32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

inline std::vector<Knock> MakeKnocks(const std::vector<Candidate>& pieces, double amount)
{
	std::vector<Knock> out;
	for (const Candidate& piece : pieces)
		out.push_back({ piece.kind, piece.layer, piece.index, amount });
	return out;
}

inline double GetTotalSize(const std::vector<Candidate>& pieces)
{
	double energy = 0;
	for (const Candidate& piece : pieces)
		energy += piece.size * piece.size;
	return std::sqrt(energy);
}

inline std::string WriteCandidates(const std::vector<Candidate>& pieces)
{
	std::string out = "[";
	for (const Candidate& piece : pieces)
		out += (out.size() > 1 ? "," : "") + std::string("[\"") + PIECE_NAMES[piece.kind] + "\"," + std::to_string(piece.layer) + "," + std::to_string(piece.index) + "," + std::to_string(piece.word) + "," + WriteReal(piece.size, 6) + "]";
	return out + "]";
}

inline void PrintKnock(const std::string& list, const std::string& test, int number, double amount, double size, const KnockResult& result)
{
	PrintLine("{\"event\":\"knock\",\"list\":\"" + list + "\",\"test\":\"" + test + "\",\"number\":" + std::to_string(number) + ",\"amount\":" + WriteReal(amount, 6) + ",\"size\":" + WriteReal(size, 6)
		+ ",\"margin\":" + WriteReal(result.margin) + ",\"winner\":" + std::to_string(result.winner) + ",\"route_changes\":" + std::to_string(result.routeChanges) + ",\"absent\":" + std::to_string(result.absent) + "}");
}

inline bool KnockLast(KnockWork& work, const std::vector<Knock>& knocks, KnockResult& result, std::string& error)
{
	std::vector<float> logits;
	result = KnockResult{};
	if (!StepWithout(work.scratch, work.before, *work.word, knocks, &logits, nullptr, result, error))
		return false;
	ReadScores(result, logits, work.a, work.b);
	return true;
}

// The eight together, each alone, each alone with the push of the eight, five draws.
inline bool TestList(KnockWork& work, const std::string& name, const std::vector<Candidate>& list, const std::vector<Candidate>& pool, std::mt19937& random, std::string& error)
{
	KnockResult result;
	double total = GetTotalSize(list);
	PrintLine("{\"event\":\"list\",\"list\":\"" + name + "\",\"pieces\":" + WriteCandidates(list) + "}");
	if (!KnockLast(work, MakeKnocks(list, 1), result, error))
		return false;
	PrintKnock(name, "together", 0, 1, total, result);
	for (size_t i = 0; i < list.size(); i++)
	{
		double amount = total / list[i].size;
		if (!KnockLast(work, MakeKnocks({ list[i] }, 1), result, error))
			return false;
		PrintKnock(name, "alone", (int)i, 1, list[i].size, result);
		if (!KnockLast(work, MakeKnocks({ list[i] }, amount), result, error))
			return false;
		PrintKnock(name, "equal_push", (int)i, amount, total, result);
	}
	for (int i = 0; i < 5; i++)
	{
		Draw draw = DrawLike(list, pool, work.scratch.model->config.layers, random);
		if (!KnockLast(work, MakeKnocks(draw.pieces, 1), result, error))
			return false;
		PrintLine("{\"event\":\"draw\",\"list\":\"" + name + "\",\"number\":" + std::to_string(i) + ",\"far_sizes\":" + std::to_string(draw.farSizes) + ",\"missing\":" + std::to_string(draw.missing) + ",\"pieces\":" + WriteCandidates(draw.pieces) + "}");
		PrintKnock(name, "draw", i, 1, GetTotalSize(draw.pieces), result);
	}
	return true;
}
