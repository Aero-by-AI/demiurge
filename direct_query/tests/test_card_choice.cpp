// The rules of CardChoice.h with a card made of numbers: where each product goes, counted by hand.
// test_card_choice      0: all good.
// test_card_choice 1    control: the time of the card counts as nothing, so a slow card is never left. It has to end with 1.
#include <cstdio>
#include <functional>

#include "../src/CardChoice.h"

static int g_bad = 0;
static double g_cost = 1;

static void Check(bool good, const char* what)
{
	if (good)
		return;
	g_bad++;
	printf("WRONG: %s\n", what);
}

static CardChoice MakeChoice()
{
	CardChoice c;
	c.on = true;
	c.window = 8;
	c.refresh = 1;
	c.lose = 2;
	c.firstWait = 2;
	c.mostWait = 8;
	c.margin = 0.10;
	c.cost = g_cost;
	return c;
}

// `products` products: the card takes card(n) ms for its n-th product, the processor always processorMs. Returns the time of all.
static double Run(CardChoice& c, int products, const std::function<double(uint64_t)>& card, double processorMs = 2)
{
	double all = 0;
	for (int i = 0; i < products; i++)
	{
		bool onCard = WantsCard(c);
		double ms = onCard ? card(c.onCard) : processorMs;
		TellCard(c, onCard, ms);
		all += ms;
	}
	return all;
}

int main(int count, char** words)
{
	if (count > 1 && words[1][0] == '1')
		g_cost = 0;
	auto fast = [](uint64_t) { return 1.0; };
	auto slow = [](uint64_t) { return 3.0; };

	CardChoice off;
	Run(off, 50, slow);
	Check(off.onCard == 0 && off.onProcessor == 0 && WantsCard(off), "off: every product goes to the card and nothing is counted");

	// 2 on the processor to know its time, then 10 times 8 on the card and 1 on the processor.
	CardChoice c = MakeChoice();
	Run(c, 2, fast);
	Check(c.onProcessor == 2 && c.onCard == 0 && c.processorMs == 2, "first the processor shows its time");
	Run(c, 90, fast);
	Check(c.use && c.onCard == 80 && c.onProcessor == 12 && c.leaves == 0 && c.cardMs == 1, "a fast card keeps the products, less one in nine");

	// Slow from the start: 2, card 8, 1, card 8 and it is left; 16 on the processor, try 8; 32, try 8; 64, try 8.
	c = MakeChoice();
	Run(c, 2 + 8 + 1 + 8, slow);
	Check(!c.use && c.leaves == 1 && c.onCard == 16 && c.left == 16, "a slow card is left after two windows lost in a row");
	Run(c, 16 + 8 + 32 + 8 + 64 + 8, slow);
	Check(!c.use && c.tries == 3 && c.returns == 0 && c.onCard == 40 && c.onProcessor == 115 && c.wait == 64, "it is tried again each time later, up to the most");
	// By now 155 products: 40 on the card at 3 ms and 115 on the processor at 2, against 465 with the card alone.
	// The card wakes: 64 more on the processor, then the try wins.
	Run(c, 64 + 8, fast);
	Check(c.use && c.returns == 1 && c.tries == 4, "the card comes back when it wins again");
	Run(c, 1 + 8, fast);
	Check(c.use && c.onCard == 56, "and keeps the products after that");

	// The margin: 1.9 ms against 2 is not enough to come back, 1.7 is.
	for (double ms : { 1.9, 1.7 })
	{
		c = MakeChoice();
		Run(c, 2 + 8 + 1 + 8 + 16, slow);
		Run(c, 8, [ms](uint64_t) { return ms; });
		Check(c.use == (ms < 1.8), "to come back the card has to win by the margin");
	}

	// One window lost, the next won: it is not left.
	c = MakeChoice();
	Run(c, 2 + 20 * 9, [](uint64_t n) { return (n / 8) % 2 == 0 ? 3.0 : 1.0; });
	Check(c.use && c.leaves == 0, "one bad window alone does not take the card out");

	// A card that sleeps for good: the whole answer costs little more than the processor alone.
	c = MakeChoice();
	c.mostWait = 64; // Waits of 16, 32 .. 512 products: 9 tries in 3000 products, 88 products on the card.
	double all = Run(c, 3000, slow);
	Check(all < 3000 * 2 * 1.03 && all >= 3000 * 2, "a card asleep costs less than 3% over the processor alone");
	// A card that is good all the time: almost the whole gain is kept.
	c = MakeChoice();
	all = Run(c, 3000, fast);
	Check(all < 3000 * (1 + 1.0 / 8), "a good card gives almost all it can");

	// The mean of the processor follows it: 2 ms, then 0.5. A card of 1 ms was the faster one and is left.
	c = MakeChoice();
	Run(c, 2 + 9 * 4, fast);
	Run(c, 9 * 30, fast, 0.5);
	Check(!c.use && c.leaves == 1, "the processor gets faster than the card: the card is left");

	printf("card choice: %d wrong\n", g_bad);
	return g_bad ? 1 : 0;
}
