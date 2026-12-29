#pragma once
// Stops at the first word where something happens.

#include "Touch.h"

enum FindKind
{
	FIND_MARGIN, // The first choice leads the second by less than `margin`.
	FIND_EXPERT, // `layer` calls `expert`.
	FIND_WINNER  // The first choice is not the one of the other run.
};

struct FindRule
{
	FindKind kind = FIND_MARGIN;
	double margin = 0;
	uint32_t layer = 0, expert = 0;
};

inline bool HasExpert(const StepTrace& step, uint32_t layer, uint32_t expert)
{
	int current = -1; // The route has no layer of its own: it belongs to the last one named.
	for (const StepTrace::Mark& mark : step.marks)
	{
		current = mark.layer >= 0 ? mark.layer : current;
		if (current != (int)layer || strcmp(mark.name, "experts"))
			continue;
		for (size_t i = 0; i < mark.count; i++)
			if (step.values[mark.start + i] == (float)expert)
				return true;
	}
	return false;
}

// other: the same words in the other run, only for FIND_WINNER. -1: it never happens.
inline int FindWord(const std::vector<TapeWord>& words, const TapeWord* other, size_t otherCount, const FindRule& rule)
{
	for (size_t t = 0; t < words.size(); t++)
	{
		bool found = false;
		if (rule.kind == FIND_MARGIN)
			found = words[t].margin < rule.margin;
		else if (rule.kind == FIND_EXPERT)
			found = HasExpert(words[t].step, rule.layer, rule.expert);
		else
			found = other && t < otherCount && words[t].winner != other[t].winner;
		if (found)
			return (int)t;
	}
	return -1;
}
