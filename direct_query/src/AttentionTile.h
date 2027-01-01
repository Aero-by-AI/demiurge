#pragma once
// What the heads of several tokens read from the positions before them, 64 heads side by side, so that a key or a value
// meets all of them while it is in the cache. The bits are those of the loop of RunAttentionBlock, one head at a time:
// each score adds its terms one after the other in a double, as SumProducts does, and each result adds its values in the
// order of the positions, a product and a sum.
// Included by Block.h.

constexpr uint32_t ATTENTION_FROM = 4; // Fewer tokens in the block than this go one head at a time.
constexpr uint32_t ATTENTION_ROWS = 8; // Values added together.

// result += weight * value, `count` times, in order.
inline void AddValues(float* result, const float* const* values, const float* weights, uint32_t count, uint32_t dim)
{
	uint32_t i = 0;
	for (; i + 16 <= dim; i += 16)
	{
		__m512 sum = _mm512_loadu_ps(result + i);
		for (uint32_t j = 0; j < count; j++)
			sum = _mm512_add_ps(sum, _mm512_mul_ps(_mm512_set1_ps(weights[j]), _mm512_loadu_ps(values[j] + i)));
		_mm512_storeu_ps(result + i, sum);
	}
	for (; i < dim; i++)
		for (uint32_t j = 0; j < count; j++)
			result[i] += weights[j] * values[j][i];
}

struct AttentionTile
{
	const float* query[TILE]; // [dim]
	float* result[TILE];      // [dim], zeros.
	const std::vector<uint32_t>* seen[TILE]; // Positions, going up.
	uint32_t count = 0;
};

// keys, values: [positions][stride], all in memory.
inline void ReadAttentionTile(const AttentionTile& tile, const float* keys, const float* values, size_t stride, uint32_t dim, float scoreScale)
{
	const int R = 5;
	const uint32_t PART = 128;
	uint32_t rows = 0;
	for (uint32_t k = 0; k < tile.count; k++)
		if (!tile.seen[k]->empty())
			rows = std::max(rows, tile.seen[k]->back() + 1);
	thread_local std::vector<float> x, scores, weights;
	std::vector<double> key((size_t)dim * R), sums((size_t)TILE * R);
	x.assign((size_t)dim * TILE, 0);
	for (uint32_t k = 0; k < tile.count; k++)
		for (uint32_t i = 0; i < dim; i++)
			x[(size_t)i * TILE + k] = tile.query[k][i];
	scores.resize((size_t)(rows + R) * TILE);
	for (uint32_t first = 0; first < rows; first += R)
	{
		uint32_t now = std::min<uint32_t>(R, rows - first);
		for (uint32_t r = 0; r < now; r++)
			for (uint32_t i = 0; i < dim; i++)
				key[(size_t)r * dim + i] = keys[(first + r) * stride + i];
		std::fill(sums.begin(), sums.end(), 0.0); // The rows past the end give scores nobody reads.
		for (uint32_t i = 0; i < dim; i += PART)
			AddTerms<R>(sums.data(), key.data() + i, dim, x.data() + (size_t)i * TILE, std::min(PART, dim - i));
		for (size_t i = 0; i < (size_t)now * TILE; i++)
			scores[(size_t)first * TILE + i] = (float)sums[i];
	}

	// Shares of each head, in the order of what it sees.
	weights.resize((size_t)rows * TILE);
	for (uint32_t k = 0; k < tile.count; k++)
	{
		const std::vector<uint32_t>& seen = *tile.seen[k];
		float* mine = weights.data() + (size_t)k * rows;
		float best = -INFINITY;
		for (size_t j = 0; j < seen.size(); j++)
		{
			mine[j] = scores[(size_t)seen[j] * TILE + k] * scoreScale;
			best = std::max(best, mine[j]);
		}
		double total = 0;
		for (size_t j = 0; j < seen.size(); j++)
		{
			mine[j] = std::exp(mine[j] - best);
			total += mine[j];
		}
		for (size_t j = 0; j < seen.size(); j++)
			mine[j] = (float)(mine[j] / total);
	}

	size_t next[TILE] = {};
	for (uint32_t first = 0; first < rows; first += ATTENTION_ROWS)
		for (uint32_t k = 0; k < tile.count; k++)
		{
			const std::vector<uint32_t>& seen = *tile.seen[k];
			const float* list[ATTENTION_ROWS];
			size_t from = next[k];
			uint32_t count = 0;
			for (; from + count < seen.size() && seen[from + count] < first + ATTENTION_ROWS; count++)
				list[count] = values + seen[from + count] * stride;
			AddValues(tile.result[k], list, weights.data() + (size_t)k * rows + from, count, dim);
			next[k] += count;
		}
}
