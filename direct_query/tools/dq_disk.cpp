// Scattered direct reads of a file: GB/s for each size of read and number of readers.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

int main(int argc, char** argv)
{
	int file = argc > 1 ? open(argv[1], O_RDONLY | O_DIRECT) : -1;
	struct stat info;
	if (file < 0 || fstat(file, &info) || info.st_size < 2 << 20)
		return printf("usage: dq_disk FILE, of 2 MB or more\n"), 1;
	for (uint64_t size : { 4ull << 10, 8ull << 10, 16ull << 10, 64ull << 10, 1ull << 20 })
		for (int readers : { 16, 64, 128 })
		{
			std::atomic<uint64_t> done{ 0 };
			auto begin = std::chrono::steady_clock::now();
			std::vector<std::thread> list;
			for (int t = 0; t < readers; t++)
				list.emplace_back([&, t]
				{
					std::mt19937_64 random(t * 7919 + size);
					void* buffer = aligned_alloc(4096, size);
					while (std::chrono::steady_clock::now() - begin < std::chrono::milliseconds(1200))
						done += std::max<int64_t>(0, pread(file, buffer, size, random() % ((info.st_size - size) / 4096) * 4096));
					free(buffer);
				});
			for (std::thread& t : list)
				t.join();
			printf("%5llu KB %3d readers %.2f GB/s\n", (unsigned long long)size >> 10, readers, done / 1e9 / std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
		}
	return 0;
}
