// Does the order of the experts in the file change how long the disk takes? Reads the file as it is, in the two ways the
// engine does, at places that stand for each order. Nothing is written.
//   text: a long prompt. READERS threads, one direct pread per piece, 232 experts of a layer.
//   word: one round of an answer. The pages are asked for ahead in 128 KB requests, then touched; 3 experts missing.
// Orders: today (three pieces, three tensors), joined (the pieces of an expert side by side), block (all the experts side
// by side), aligned (today, each piece from the start of a page), random (as many pieces, anywhere: the control).
// usage: disk_order FILE.gguf TURNS READERS OFFSET...   (offsets of the expert tensors, gate, up and down of each layer in turn)

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <atomic>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

constexpr uint64_t PIECE = 1114112, PAGE = 4096;
constexpr uint32_t TEXT_EXPERTS = 232, WORD_EXPERTS = 3, WORD_ROUNDS = 8;
const char* ORDERS[5] = { "today", "joined", "block", "aligned", "random" };

struct Span
{
	uint64_t at;
	uint64_t size;
};

static double GetSeconds()
{
	return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The reads of `count` experts in one order. `tensors`: where each tensor of 256 pieces starts.
static std::vector<Span> PickSpans(int order, uint32_t count, const std::vector<uint64_t>& tensors, std::mt19937& random)
{
	std::vector<uint64_t> sorted = tensors;
	std::sort(sorted.begin(), sorted.end());
	std::vector<Span> spans;
	uint32_t three = random() % (tensors.size() / 3) * 3;
	std::vector<uint32_t> experts(256);
	for (uint32_t i = 0; i < 256; i++)
		experts[i] = i;
	std::shuffle(experts.begin(), experts.end(), random);
	experts.resize(count);
	std::sort(experts.begin(), experts.end());
	if (order == 0 || order == 3)
		for (uint32_t e : experts)
			for (uint32_t t = 0; t < 3; t++)
			{
				uint64_t at = tensors[three + t] + e * PIECE;
				spans.push_back({ order == 3 ? at / PAGE * PAGE : at, PIECE });
			}
	if (order == 1) // Places for whole experts inside the tensors: 85 in each.
	{
		std::vector<uint32_t> places(tensors.size() * 85);
		for (uint32_t i = 0; i < places.size(); i++)
			places[i] = i;
		// The experts of a layer stay in one stretch of 256 places, as they would in the file.
		uint32_t first = random() % (places.size() - 256);
		for (uint32_t e : experts)
			spans.push_back({ sorted[(first + e) / 85] + (first + e) % 85 * 3 * PIECE, 3 * PIECE });
	}
	if (order == 2) // Three tensors in a row in the file.
	{
		uint32_t t;
		do
			t = random() % (sorted.size() - 2);
		while (sorted[t + 2] - sorted[t] != 512 * PIECE);
		uint64_t start = sorted[t] + random() % (768 - count * 3) * PIECE;
		for (uint32_t i = 0; i < count; i++)
			spans.push_back({ start + i * 3 * PIECE, 3 * PIECE });
	}
	if (order == 4)
		for (uint32_t i = 0; i < count * 3; i++)
			spans.push_back({ tensors[random() % tensors.size()] + random() % 256 * PIECE, PIECE });
	return spans;
}

static double ReadDirect(int file, const std::vector<Span>& spans, uint32_t readers, std::vector<uint8_t*>& buffers)
{
	std::atomic<size_t> next = 0;
	std::vector<std::thread> threads;
	double begin = GetSeconds();
	for (uint32_t r = 0; r < readers; r++)
		threads.emplace_back([&, r]
		{
			for (size_t i; (i = next++) < spans.size();)
			{
				uint64_t first = spans[i].at / PAGE * PAGE, wanted = (spans[i].at + spans[i].size - first + PAGE - 1) / PAGE * PAGE;
				for (uint64_t got = 0; got < wanted;)
				{
					ssize_t part = pread(file, buffers[r] + got, wanted - got, (off_t)(first + got));
					if (part <= 0)
						exit(3);
					got += part;
				}
			}
		});
	for (std::thread& thread : threads)
		thread.join();
	return GetSeconds() - begin;
}

static uint64_t g_resident = 0, g_pages = 0, g_sum = 0;

static double ReadMapped(int file, uint8_t* map, const std::vector<Span>& spans)
{
	std::vector<unsigned char> in;
	for (const Span& s : spans)
	{
		uint64_t first = s.at / PAGE * PAGE, size = s.at + s.size - first;
		madvise(map + first, size, MADV_DONTNEED);
		posix_fadvise(file, (off_t)first, (off_t)((size + PAGE - 1) / PAGE * PAGE), POSIX_FADV_DONTNEED);
		in.assign((size + PAGE - 1) / PAGE, 0);
		mincore(map + first, size, in.data());
		for (unsigned char page : in)
			g_resident += page & 1;
		g_pages += in.size();
	}
	double begin = GetSeconds();
	for (const Span& s : spans)
		for (uint64_t at = s.at / PAGE * PAGE; at < s.at + s.size; at += 128 << 10)
			madvise(map + at, std::min<uint64_t>(s.at + s.size - at, 128 << 10), MADV_WILLNEED);
	uint64_t sum = 0;
	#pragma omp parallel for schedule(dynamic, 1) reduction(+ : sum) num_threads(16)
	for (size_t i = 0; i < spans.size(); i++)
		for (uint64_t at = 0; at < spans[i].size; at += PAGE)
			sum += map[spans[i].at + at];
	g_sum += sum;
	return GetSeconds() - begin;
}

int main(int argc, char** argv)
{
	if (argc < 7 || atoi(argv[3]) < 1)
		return printf("usage: disk_order FILE TURNS READERS OFFSET OFFSET OFFSET...   where gate, up and down of each layer start\n"), 2;
	uint32_t turns = atoi(argv[2]), readers = atoi(argv[3]);
	int direct = open(argv[1], O_RDONLY | O_DIRECT), plain = open(argv[1], O_RDONLY);
	struct stat info;
	if (direct < 0 || plain < 0 || fstat(plain, &info) != 0)
		return 2;
	uint8_t* map = (uint8_t*)mmap(nullptr, info.st_size, PROT_READ, MAP_SHARED, plain, 0);
	std::vector<uint64_t> tensors; // gate, up and down of each layer.
	for (int i = 4; i < argc; i++)
		tensors.push_back(strtoull(argv[i], nullptr, 10));
	std::vector<uint8_t*> buffers(readers);
	for (uint8_t*& buffer : buffers)
		buffer = (uint8_t*)aligned_alloc(PAGE, 3 * PIECE + 2 * PAGE);
	std::mt19937 random(20261228);
	printf("scene\tturn\torder\tMB\tseconds\n");
	for (uint32_t turn = 0; turn < turns; turn++)
		for (int scene = 0; scene < 2; scene++)
		{
			int orders[5] = { 0, 1, 2, 3, 4 };
			std::shuffle(orders, orders + 5, random);
			for (int order : orders)
			{
				double seconds = 0, bytes = 0;
				for (uint32_t i = 0; i < (scene ? WORD_ROUNDS : 1); i++)
				{
					std::vector<Span> spans = PickSpans(order, scene ? WORD_EXPERTS : TEXT_EXPERTS, tensors, random);
					for (const Span& s : spans)
						bytes += s.size;
					seconds += scene ? ReadMapped(plain, map, spans) : ReadDirect(direct, spans, readers, buffers);
				}
				printf("%s\t%u\t%s\t%.1f\t%.6f\n", scene ? "word" : "text", turn, ORDERS[order], bytes / 1e6, seconds);
			}
		}
	fprintf(stderr, "pages already in memory before the mapped reads: %.2f%% (%llu)\n", 100.0 * g_resident / g_pages, (unsigned long long)g_sum % 10);
	return 0;
}
