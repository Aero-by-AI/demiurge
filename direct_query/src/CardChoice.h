#pragma once
// Whether a product goes to the card, by the time the card takes to hand it back. Nobody looks at the clock of the card:
// a card that sleeps between tokens hands the product back late, loses to the processor and is left; from time to time it
// is tried again, and comes back when it wins by a margin. The card and the processor give the same bits, so the choice
// never changes a result.
//
// One CardChoice for each kind of product: its times are only compared with times of the same kind.
// Off until `on`: every product goes to the card, as before. The rules have no card in them: tests/test_card_choice.cpp.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>

struct CardChoice
{
	bool on = false;
	uint32_t window = 30;  // Products in one judgement.
	uint32_t refresh = 1;  // With the card in use, one product on the processor each this many windows: its time may change too.
	uint32_t lose = 2;     // Windows in a row that the card has to lose before it is left.
	uint32_t firstWait = 8, mostWait = 512; // Windows on the processor before the next try; twice as many after each try that fails.
	double margin = 0.10;  // The card comes back only if it wins by this much.
	double cost = 1;       // For the tests: the time of the card counts this many times.

	bool use = true;       // The card is the choice now.
	bool trying = false;   // Left, and being tried again in this window.
	double cardMs = -1, processorMs = -1; // Last means. Below zero: not known yet.
	double sum = 0;
	uint32_t count = 0, lost = 0, sinceRefresh = 0;
	uint64_t wait = 0, left = 0;          // Products on the processor until the next try.
	uint64_t leaves = 0, returns = 0, tries = 0, onCard = 0, onProcessor = 0;
};

// Before a product: true sends it to the card.
inline bool WantsCard(const CardChoice& c)
{
	if (!c.on)
		return true;
	if (c.processorMs < 0)
		return false; // First the processor shows how long it takes.
	if (c.use)
		return c.sinceRefresh < c.refresh; // After `refresh` windows, one product is the new measure of the processor.
	return c.trying;
}

inline void LeaveCard(CardChoice& c, bool first)
{
	c.use = c.trying = false;
	c.wait = first ? (uint64_t)c.firstWait * c.window : std::min(c.wait * 2, (uint64_t)c.mostWait * c.window);
	c.left = c.wait;
	c.sum = 0;
	c.count = 0;
}

// After a product: where it was done and how long the whole of it took, in milliseconds.
inline void TellCard(CardChoice& c, bool onCard, double ms)
{
	if (!c.on)
		return;
	if (onCard)
		c.onCard++;
	else
		c.onProcessor++;
	if (c.processorMs < 0)
	{
		c.sum += ms;
		if (++c.count >= std::max(1u, c.window / 4))
		{
			c.processorMs = c.sum / c.count;
			c.sum = 0;
			c.count = 0;
		}
		return;
	}
	if (!onCard)
	{
		c.processorMs += (ms - c.processorMs) / 8;
		if (c.use)
			c.sinceRefresh = 0;
		else if (!c.trying && c.left > 0 && --c.left == 0)
		{
			c.trying = true;
			c.sum = 0;
			c.count = 0;
		}
		return;
	}
	c.sum += ms * c.cost;
	if (++c.count < c.window)
		return;
	c.cardMs = c.sum / c.count;
	c.sum = 0;
	c.count = 0;
	if (c.use)
	{
		c.sinceRefresh++;
		c.lost = c.cardMs > c.processorMs ? c.lost + 1 : 0;
		if (c.lost >= c.lose)
		{
			c.leaves++;
			c.lost = 0;
			LeaveCard(c, true);
		}
		return;
	}
	c.tries++;
	if (c.cardMs < c.processorMs * (1 - c.margin))
	{
		c.use = true;
		c.trying = false;
		c.lost = 0;
		c.sinceRefresh = 0;
		c.returns++;
	}
	else
		LeaveCard(c, false);
}

struct CardChoices
{
	CardChoice linearIn, linearOut, output; // The two large matrices of the linear layers, and the output layer.
};

inline CardChoices& GetCardChoices()
{
	static CardChoices* choices = new CardChoices;
	return *choices;
}

inline std::string WriteCardChoice(const char* name, const CardChoice& c)
{
	char text[320];
	snprintf(text, sizeof text, "\"%s\":{\"on_card\":%s,\"card_ms\":%.3f,\"processor_ms\":%.3f,\"left\":%llu,\"came_back\":%llu,\"tries\":%llu,\"products_card\":%llu,\"products_processor\":%llu}",
		name, c.use ? "true" : "false", c.cardMs, c.processorMs, (unsigned long long)c.leaves, (unsigned long long)c.returns, (unsigned long long)c.tries, (unsigned long long)c.onCard, (unsigned long long)c.onProcessor);
	return text;
}

inline std::string WriteCardChoices()
{
	const CardChoices& s = GetCardChoices();
	return "{\"event\":\"card_choice\"," + WriteCardChoice("linear_in", s.linearIn) + "," + WriteCardChoice("linear_out", s.linearOut) + "," + WriteCardChoice("output", s.output) + "}";
}
