#pragma once
// The graphics card, as the rest of the engine sees it: memory, matrices and products. Plain C++: DeviceKernels.h has the other side.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "DeviceRows.h"

constexpr uint32_t DEVICE_COLUMNS = 8; // The most inputs of one job.

// One matrix, or one expert of it, times `count` inputs that follow one another in memory.
struct DeviceJob
{
	DeviceMatrix weight;
	DeviceInput input;
	float* out = nullptr;
	uint32_t expert = 0;
	uint32_t count = 1;
	uint32_t inputStride = 0;  // Values from one input to the next,
	uint32_t outStride = 0;    // and from one output row to the next.
};

struct DeviceInfo
{
	std::string name;
	uint64_t freeBytes = 0;
	uint64_t allBytes = 0;
};

// All of them return false and fill `error` when the card says no.
bool OpenDevice(DeviceInfo& info, std::string& error);
void CloseDevice();
bool TakeDeviceMemory(void*& memory, size_t bytes, std::string& error);
void FreeDeviceMemory(void* memory);
bool CopyToDevice(void* to, const void* from, size_t bytes, std::string& error);
bool CopyFromDevice(void* to, const void* from, size_t bytes, std::string& error);
// Starts the products and does not wait: what comes next on the card comes after them.
bool RunDeviceJobs(const std::vector<DeviceJob>& jobs, std::string& error);
// digits and scales of `count` inputs of `cols` reals. *wrong grows when a value left the usual range.
bool CloseDeviceInputs(const float* reals, int8_t* digits, uint16_t* scales, uint32_t cols, uint32_t count, uint32_t* wrong, std::string& error);
bool WaitDevice(std::string& error);
