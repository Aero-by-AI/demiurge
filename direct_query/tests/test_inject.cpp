// The solve of Inject.h against the math, on drawn problems: the change of rank R has the lowest cost that any matrix of rank R can have.
//     cost(M) = |M X - T|^2 + ridge |M|^2;   lowest = |T|^2 - (sum of the R largest eigenvalues of T^T K (K + ridge)^-1 T)
#include "../src/Inject.h"

int main()
{
	std::mt19937 random(3);
	std::normal_distribution<double> draw;
	int bad = 0;
	for (int turn = 0; turn < 12; turn++)
	{
		InjectRows rows;
		rows.count = 30 + turn * 9;
		rows.width = 48 + (turn % 3) * 16;
		rows.hidden = 40;
		uint32_t deep = 6 + turn;
		std::vector<double> a((size_t)rows.count * deep), b((size_t)deep * rows.width), d((size_t)deep * rows.hidden), x, wishes;
		for (std::vector<double>* list : { &a, &b, &d })
			for (double& value : *list)
				value = draw(random);
		MultiplyRows(a.data(), rows.count, deep, b.data(), rows.width, x);
		MultiplyRows(a.data(), rows.count, deep, d.data(), rows.hidden, wishes);
		for (double& value : x)
			value += 0.3 * draw(random);
		for (double& value : wishes)
			value += 0.3 * draw(random);
		for (uint32_t i = 0; i < rows.count; i++)
			rows.folds.push_back(i % INJECT_FOLDS);
		rows.x.assign(x.begin(), x.end());
		rows.wishes = wishes;
		InjectOptions options;
		options.rank = 3 + turn % 5;
		options.ridge = turn % 2 ? 0.05 : 0;
		InjectPlace place;
		InjectSolve solve;
		std::vector<float> folded;
		std::string error;
		if (!SolvePlace(rows, options, place, solve, &folded, error))
			return printf("FAIL %s\n", error.c_str()), 1;
		// The cost, with the matrix itself.
		std::vector<double> turned = SwapSides(place.up.data(), place.rank, rows.hidden), matrix;
		MultiplyRows(turned.data(), rows.hidden, place.rank, place.read.data(), rows.width, matrix);
		double mean = 0, ridge, cost = 0, whole = 0;
		for (float value : rows.x)
			mean += (double)value * value / rows.count;
		ridge = solve.ridge * mean;
		for (double value : matrix)
			cost += ridge * value * value;
		for (uint32_t i = 0; i < rows.count; i++)
			for (uint32_t j = 0; j < rows.hidden; j++)
			{
				double give = 0, wish = rows.wishes[(size_t)i * rows.hidden + j];
				for (uint32_t k = 0; k < rows.width; k++)
					give += matrix[(size_t)j * rows.width + k] * rows.x[(size_t)i * rows.width + k];
				cost += (give - wish) * (give - wish);
				whole += wish * wish;
			}
		// The lowest: K and its shrunk copy, by hand.
		std::vector<double> match((size_t)rows.count * rows.count), alpha, near, all, axes, sides = SwapSides(rows.wishes.data(), rows.count, rows.hidden), part;
		for (uint32_t i = 0; i < rows.count; i++)
			for (uint32_t j = 0; j < rows.count; j++)
				for (uint32_t k = 0; k < rows.width; k++)
					match[(size_t)i * rows.count + j] += (double)rows.x[(size_t)i * rows.width + k] * rows.x[(size_t)j * rows.width + k];
		std::vector<uint32_t> every(rows.count);
		std::iota(every.begin(), every.end(), 0u);
		SolvePart(match, rows.count, every, ridge, rows.wishes, rows.hidden, alpha);
		MultiplyRows(match.data(), rows.count, rows.count, alpha.data(), rows.hidden, near);
		MultiplyRows(sides.data(), rows.hidden, rows.count, near.data(), rows.hidden, all);
		SplitMatrix(all, rows.hidden, axes);
		double lowest = whole;
		MultiplyRows(axes.data(), rows.hidden, rows.hidden, all.data(), rows.hidden, part);
		for (uint32_t r = 0; r < options.rank; r++)
			for (uint32_t j = 0; j < rows.hidden; j++)
				lowest -= part[(size_t)r * rows.hidden + j] * axes[(size_t)r * rows.hidden + j];
		// What a fold gives does not depend on its own wishes.
		bool good = std::fabs(cost / lowest - 1) < 1e-4 && solve.cut < 2e-3 && place.rank == options.rank;
		printf("%s rows %u width %u rank %u ridge %.3g: cost %.6f lowest %.6f of %.3f, 16 bits %.1e\n", good ? "ok" : "WRONG:", rows.count, rows.width, place.rank, solve.ridge, cost, lowest, whole, solve.cut);
		bad += !good;
	}
	printf(bad ? "FAIL %d\n" : "PASS math\n", bad);
	return bad != 0;
}
