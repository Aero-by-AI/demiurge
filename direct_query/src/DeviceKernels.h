#pragma once
// What runs on the card. Compiled apart, by the compiler of the card, with -ffp-contract=off: the formulas of DeviceRows.h
// must keep every rounding they have.

#include <hip/hip_runtime.h>

#include <algorithm>

#include "Device.h"

constexpr uint32_t WAVES = 8; // Of 32 lanes, in a group.
constexpr uint32_t DEVICE_JOBS = 1024; // Of one launch.
constexpr uint32_t DEVICE_LAUNCHES = 256; // Between two waits.

struct DeviceState
{
	hipStream_t stream = nullptr;
	DeviceJob* jobs = nullptr; // Memory of the processor that the card reads: [DEVICE_LAUNCHES][DEVICE_JOBS]
	uint32_t launch = 0;
};

inline DeviceState g_device;

inline bool CheckDevice(hipError_t result, const char* what, std::string& error)
{
	if (result == hipSuccess)
		return true;
	error = std::string(what) + ": " + hipGetErrorString(result);
	return false;
}

__device__ inline void AddLanes(LaneSum& part)
{
	for (int step = 16; step > 0; step >>= 1)
	{
		part.sum += __shfl_xor(part.sum, step);
		part.size += __shfl_xor(part.size, step);
	}
}

// A wave takes a row and reads it once for all the inputs.
template <int N, bool DIGITS>
__device__ inline void SumRow(const DeviceJob& job, uint32_t row, uint32_t lane, LaneSum* parts)
{
	const DeviceMatrix& w = job.weight;
	const void* values = GetDeviceRow(w, job.expert, row);
	if constexpr (DIGITS)
	{
		uint32_t blocks = w.cols / 32;
		const uint16_t* scales = w.scales + ((size_t)job.expert * w.rows + row) * blocks;
		for (uint32_t b = lane; b < blocks; b += DEVICE_LANES)
		{
			const uint4* from = (const uint4*)values + 2 * b;
			uint4 low = from[0], high = from[1];
			uint32_t weights[8] = { low.x, low.y, low.z, low.w, high.x, high.y, high.z, high.w };
			uint16_t scale = scales[b];
			for (int c = 0; c < N; c++)
			{
				const uint4* x = (const uint4*)(job.input.digits + (size_t)c * job.inputStride) + 2 * b;
				uint4 first = x[0], second = x[1];
				uint32_t digits[8] = { first.x, first.y, first.z, first.w, second.x, second.y, second.z, second.w };
				AddBlockQ8(parts[c], weights, scale, digits, job.input.scales[(size_t)c * job.inputStride / 32 + b], false);
			}
		}
	}
	else
		for (uint32_t run = lane * 8; run < w.cols; run += DEVICE_LANES * 8)
			for (uint32_t i = run; i < run + 8 && i < w.cols; i++)
			{
				float weight = OpenReal(w, values, i);
				for (int c = 0; c < N; c++)
					AddReal(parts[c], weight, job.input.reals[(size_t)c * job.inputStride + i]);
			}
}

template <int N, bool DIGITS>
__global__ __launch_bounds__(WAVES * DEVICE_LANES) void RunRowsKernel(const DeviceJob* jobs)
{
	const DeviceJob job = jobs[blockIdx.y];
	uint32_t row = blockIdx.x * WAVES + threadIdx.x / DEVICE_LANES, lane = threadIdx.x % DEVICE_LANES;
	if (row >= job.weight.rows)
		return;
	LaneSum parts[N];
	SumRow<N, DIGITS>(job, row, lane, parts);
	for (int c = 0; c < N; c++)
	{
		AddLanes(parts[c]);
		float out;
		if (!CheckTotal(parts[c].sum, (double)parts[c].size * SIZE_SLACK, GetTerms(job.weight), out))
		{
			DeviceInput x = job.input;
			x.reals += (size_t)c * job.inputStride;
			x.digits += (size_t)c * job.inputStride;
			x.scales += (size_t)c * job.inputStride / 32;
			bool settled = false;
			if (DIGITS)
			{
				LaneSum part = SumLane(job.weight, job.expert, row, x, lane, DEVICE_LANES, true);
				AddLanes(part);
				settled = CheckTotal(part.sum, (double)part.size * SIZE_SLACK, GetTerms(job.weight), out);
			}
			if (!settled && lane == 0)
				out = SumStrict(job.weight, job.expert, row, x);
		}
		if (lane == 0)
			job.out[(size_t)c * job.outStride + row] = out;
	}
}

__global__ void CloseInputsKernel(const float* reals, int8_t* digits, uint16_t* scales, uint32_t blocks, uint32_t* wrong)
{
	uint32_t block = blockIdx.x * blockDim.x + threadIdx.x;
	if (block >= blocks)
		return;
	alignas(4) int8_t mine[32];
	uint16_t scale;
	if (!CloseBlock(reals + (size_t)block * 32, mine, scale))
	{
		atomicAdd(wrong, 1u);
		return;
	}
	memcpy(digits + (size_t)block * 32, mine, 32);
	scales[block] = scale;
}

bool OpenDevice(DeviceInfo& info, std::string& error)
{
	hipDeviceProp_t properties;
	size_t free = 0, all = 0;
	if (!CheckDevice(hipSetDevice(0), "card", error) || !CheckDevice(hipGetDeviceProperties(&properties, 0), "card", error) || !CheckDevice(hipMemGetInfo(&free, &all), "memory", error))
		return false;
	info.name = std::string(properties.name) + " " + properties.gcnArchName;
	info.freeBytes = free;
	info.allBytes = all;
	return CheckDevice(hipStreamCreate(&g_device.stream), "queue", error) && CheckDevice(hipHostMalloc((void**)&g_device.jobs, sizeof(DeviceJob) * DEVICE_JOBS * DEVICE_LAUNCHES), "jobs", error);
}

void CloseDevice()
{
	if (g_device.stream)
	{
		(void)hipStreamSynchronize(g_device.stream);
		(void)hipStreamDestroy(g_device.stream);
	}
	if (g_device.jobs)
		(void)hipHostFree(g_device.jobs);
	g_device = DeviceState{};
}

bool TakeDeviceMemory(void*& memory, size_t bytes, std::string& error)
{
	return CheckDevice(hipMalloc(&memory, bytes), "memory", error);
}

void FreeDeviceMemory(void* memory)
{
	if (memory)
		(void)hipFree(memory);
}

bool CopyToDevice(void* to, const void* from, size_t bytes, std::string& error)
{
	return CheckDevice(hipMemcpyAsync(to, from, bytes, hipMemcpyHostToDevice, g_device.stream), "copy", error) && WaitDevice(error);
}

bool CopyFromDevice(void* to, const void* from, size_t bytes, std::string& error)
{
	return CheckDevice(hipMemcpyAsync(to, from, bytes, hipMemcpyDeviceToHost, g_device.stream), "copy", error) && WaitDevice(error);
}

bool WaitDevice(std::string& error)
{
	g_device.launch = 0;
	return CheckDevice(hipStreamSynchronize(g_device.stream), "wait", error);
}

template <bool DIGITS>
inline void LaunchRows(uint32_t count, dim3 grid, const DeviceJob* jobs)
{
	dim3 group(WAVES * DEVICE_LANES);
	switch (count)
	{
	case 1: RunRowsKernel<1, DIGITS><<<grid, group, 0, g_device.stream>>>(jobs); break;
	case 2: RunRowsKernel<2, DIGITS><<<grid, group, 0, g_device.stream>>>(jobs); break;
	case 3: RunRowsKernel<3, DIGITS><<<grid, group, 0, g_device.stream>>>(jobs); break;
	case 4: RunRowsKernel<4, DIGITS><<<grid, group, 0, g_device.stream>>>(jobs); break;
	case 5: RunRowsKernel<5, DIGITS><<<grid, group, 0, g_device.stream>>>(jobs); break;
	case 6: RunRowsKernel<6, DIGITS><<<grid, group, 0, g_device.stream>>>(jobs); break;
	case 7: RunRowsKernel<7, DIGITS><<<grid, group, 0, g_device.stream>>>(jobs); break;
	case 8: RunRowsKernel<8, DIGITS><<<grid, group, 0, g_device.stream>>>(jobs); break;
	}
}

bool RunDeviceJobs(const std::vector<DeviceJob>& jobs, std::string& error)
{
	// One launch for each kind of weight and number of inputs.
	for (uint32_t count = 1; count <= DEVICE_COLUMNS; count++)
		for (bool digits : { true, false })
		{
			uint32_t taken = 0, rows = 0;
			DeviceJob* list = nullptr;
			auto launch = [&]
			{
				if (!taken)
					return true;
				dim3 grid((rows + WAVES - 1) / WAVES, taken);
				if (digits)
					LaunchRows<true>(count, grid, list);
				else
					LaunchRows<false>(count, grid, list);
				taken = rows = 0;
				return CheckDevice(hipGetLastError(), "launch", error);
			};
			for (const DeviceJob& job : jobs)
			{
				if (job.count != count || (job.weight.type == DEVICE_Q8) != digits)
					continue;
				if (!taken)
				{
					if (g_device.launch == DEVICE_LAUNCHES && !WaitDevice(error)) // The card may still be reading the old lists.
						return false;
					list = g_device.jobs + (size_t)g_device.launch++ * DEVICE_JOBS;
				}
				list[taken++] = job;
				rows = std::max(rows, job.weight.rows);
				if (taken == DEVICE_JOBS && !launch())
					return false;
			}
			if (!launch())
				return false;
		}
	return true;
}

bool CloseDeviceInputs(const float* reals, int8_t* digits, uint16_t* scales, uint32_t cols, uint32_t count, uint32_t* wrong, std::string& error)
{
	uint32_t blocks = cols / 32 * count;
	CloseInputsKernel<<<(blocks + 255) / 256, 256, 0, g_device.stream>>>(reals, digits, scales, blocks, wrong);
	return CheckDevice(hipGetLastError(), "launch", error);
}
