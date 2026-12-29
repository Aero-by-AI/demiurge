#pragma once
// FastRows.h on the card, or on the processor when Q4_GPU_EMU is on. Plain C++ sees only FastDevice.h.

#include <algorithm>
#include <string>
#include <vector>

#include "FastDevice.h"
#include "FastRows.h"

constexpr uint32_t FAST_JOBS = 256;     // Of one launch.
constexpr uint32_t FAST_LAUNCHES = 64;  // Between two waits.

struct FastState
{
	hipStream_t stream = nullptr;
	FastJob* jobs = nullptr;   // Memory of the processor that the card reads: [FAST_LAUNCHES][FAST_JOBS]
	FastList* lists = nullptr; // On the card: [FAST_LAUNCHES]
	uint32_t launch = 0;
};

inline FastState g_fast;

inline bool CheckFast(hipError_t result, const char* what, std::string& error)
{
	if (result == hipSuccess)
		return true;
	error = std::string(what) + ": " + hipGetErrorString(result);
	return false;
}

bool OpenFast(std::string& error)
{
	return CheckFast(hipSetDevice(0), "card", error) && CheckFast(hipStreamCreate(&g_fast.stream), "queue", error)
		&& CheckFast(hipHostMalloc((void**)&g_fast.jobs, sizeof(FastJob) * FAST_JOBS * FAST_LAUNCHES, hipHostMallocDefault), "jobs", error)
		&& CheckFast(hipMalloc((void**)&g_fast.lists, sizeof(FastList) * FAST_LAUNCHES), "lists", error);
}

void CloseFast()
{
	if (g_fast.stream)
	{
		(void)hipStreamSynchronize(g_fast.stream);
		(void)hipStreamDestroy(g_fast.stream);
	}
	if (g_fast.jobs)
		(void)hipHostFree(g_fast.jobs);
	if (g_fast.lists)
		(void)hipFree(g_fast.lists);
	g_fast = FastState{};
}

bool TakeFastMemory(void*& memory, size_t bytes, std::string& error)
{
	return CheckFast(hipMalloc(&memory, bytes), "memory", error);
}

void FreeFastMemory(void* memory)
{
	if (memory)
		(void)hipFree(memory);
}

bool CopyToFast(void* to, const void* from, size_t bytes, std::string& error)
{
	return CheckFast(hipMemcpyAsync(to, from, bytes, hipMemcpyHostToDevice, g_fast.stream), "copy", error) && CheckFast(hipStreamSynchronize(g_fast.stream), "wait", error);
}

bool CopyFromFast(void* to, const void* from, size_t bytes, std::string& error)
{
	return CheckFast(hipMemcpyAsync(to, from, bytes, hipMemcpyDeviceToHost, g_fast.stream), "copy", error) && CheckFast(hipStreamSynchronize(g_fast.stream), "wait", error);
}

bool WaitFast(uint64_t* settled, bool& lost, std::string& error)
{
	if (!CheckFast(hipStreamSynchronize(g_fast.stream), "wait", error))
		return false;
	lost = false;
	for (uint32_t i = 0; i < g_fast.launch && settled; i++)
	{
		uint32_t count = 0;
		if (!CopyFromFast(&count, &g_fast.lists[i].count, 4, error))
			return false;
		*settled += count;
		lost = lost || count > FAST_LIST;
	}
	g_fast.launch = 0;
	return true;
}

bool RunFastJobs(const std::vector<FastJob>& jobs, std::string& error)
{
	std::vector<bool> done(jobs.size());
	for (size_t first = 0; first < jobs.size(); first++)
	{
		if (done[first])
			continue;
		if (g_fast.launch == FAST_LAUNCHES)
		{
			error = "too many launches without a wait";
			return false;
		}
		const FastMatrix& like = jobs[first].weight;
		FastJob* list = g_fast.jobs + (size_t)g_fast.launch * FAST_JOBS;
		uint32_t taken = 0, rows = 0;
		for (size_t i = first; i < jobs.size() && taken < FAST_JOBS; i++)
		{
			const FastMatrix& w = jobs[i].weight;
			if (done[i] || jobs[i].count != jobs[first].count || w.type != like.type || w.cols != like.cols || memcmp(&w.layout, &like.layout, sizeof(FastLayout)))
				continue;
			done[i] = true;
			list[taken++] = jobs[i];
			rows = std::max(rows, w.rows);
		}
		FastList* entries = g_fast.lists + g_fast.launch++;
		if (!CheckFast(hipMemsetAsync(entries, 0, 16, g_fast.stream), "list", error))
			return false;
		if (!LaunchFastRows(like.type, like.layout, jobs[first].count, rows, taken, list, entries, g_fast.stream))
		{
			error = "no kernel for this shape";
			return false;
		}
		if (!CheckFast(hipGetLastError(), "launch", error))
			return false;
	}
	return true;
}

bool PlaceFastInputs(const float* from, const FastLayout& layout, uint32_t cols, uint32_t count, const FastInput& to, uint32_t* wrong, std::string& error)
{
	Q4_LAUNCH(PlaceInputKernel, dim3((cols / 32 * count + FAST_GROUP - 1) / FAST_GROUP), dim3(FAST_GROUP), 16, g_fast.stream, from, layout, cols, count, (int8_t*)to.digits, (uint32_t*)to.scales, (float*)to.reals, wrong);
	return CheckFast(hipGetLastError(), "launch", error);
}
