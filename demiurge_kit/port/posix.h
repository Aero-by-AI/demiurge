#pragma once
// What the engine asks of Linux, said to Windows. Only the build for Windows includes it (-include), on a copy of the sources (stage.py).
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <malloc.h>

#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <io.h>
#include <string>
#include <thread>

#define PROT_READ 1
#define PROT_WRITE 2
#define MAP_PRIVATE 2
#define MAP_ANONYMOUS 32
#define MAP_NORESERVE 0
#define MAP_FAILED ((void*)-1)
#define MADV_WILLNEED 3
#define MADV_DONTNEED 4 // madvise does nothing with it: the memory given back stays ours.
#define MADV_HUGEPAGE 14
#ifndef SIGUSR1
#define SIGUSR1 10
#endif

// Only memory of our own: the files are mapped by GgufRead.h.
inline void* mmap(void*, size_t bytes, int, int, int, int64_t)
{
	void* memory = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
	return memory ? memory : MAP_FAILED;
}

inline int madvise(void* first, size_t bytes, int advice)
{
	if (advice != MADV_WILLNEED)
		return 0;
	WIN32_MEMORY_RANGE_ENTRY range = { first, bytes };
	return PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0) ? 0 : -1;
}

inline int mlock(const void* first, size_t bytes)
{
	SIZE_T least = 0, most = 0; // What may be held has to grow first.
	if (!GetProcessWorkingSetSize(GetCurrentProcess(), &least, &most) || !SetProcessWorkingSetSize(GetCurrentProcess(), least + bytes + 65536, most + bytes + 65536))
		return -1;
	return VirtualLock((void*)first, bytes) ? 0 : -1;
}

// The file as a number, read around the memory of the system. Several threads read at once: each call waits for its own event.
inline int OpenDirect(const wchar_t* path)
{
	HANDLE file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
	return file == INVALID_HANDLE_VALUE ? -1 : _open_osfhandle((intptr_t)file, _O_RDONLY | _O_BINARY);
}

inline int64_t pread(int file, void* buffer, size_t bytes, int64_t offset)
{
	static thread_local HANDLE event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
	OVERLAPPED place = {};
	place.Offset = (DWORD)offset;
	place.OffsetHigh = (DWORD)((uint64_t)offset >> 32);
	place.hEvent = event;
	HANDLE handle = (HANDLE)_get_osfhandle(file);
	DWORD got = 0;
	if (!ReadFile(handle, buffer, (DWORD)bytes, nullptr, &place) && GetLastError() != ERROR_IO_PENDING)
		return GetLastError() == ERROR_HANDLE_EOF ? 0 : -1;
	if (!GetOverlappedResult(handle, &place, &got, TRUE))
		return GetLastError() == ERROR_HANDLE_EOF ? 0 : -1;
	return got;
}

inline void* aligned_alloc(size_t to, size_t bytes) { return _aligned_malloc(bytes, to); }

// `signal(SIGUSR1, ...)`: the panel sets the event demiurge-stop-PID (panel/engine.py).
inline void WaitForStop(void (*work)(int))
{
	std::thread([work]
		{
			HANDLE event = CreateEventW(nullptr, FALSE, FALSE, (L"Local\\demiurge-stop-" + std::to_wstring(GetCurrentProcessId())).c_str());
			while (event && WaitForSingleObject(event, INFINITE) == WAIT_OBJECT_0)
				work(SIGUSR1);
		}).detach();
}

// Every file as it is, with no change of line ends.
inline const bool g_plainFiles = []
{
	_set_fmode(_O_BINARY);
	_setmode(0, _O_BINARY);
	_setmode(1, _O_BINARY);
	return true;
}();
