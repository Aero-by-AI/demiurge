#pragma once
// The second way of multiplying on the card, as the rest of the engine sees it. FastKernels.h has the other side.

#include <cstddef>
#include <string>
#include <vector>

#include "FastTypes.h"

constexpr uint32_t FAST_INPUTS[] = { 8, 3, 2, 1 }; // The numbers of inputs a job can have.

// All of them return false and fill `error` when the card says no.
bool OpenFast(std::string& error);
void CloseFast();
bool TakeFastMemory(void*& memory, size_t bytes, std::string& error);
void FreeFastMemory(void* memory);
bool CopyToFast(void* to, const void* from, size_t bytes, std::string& error);
bool CopyFromFast(void* to, const void* from, size_t bytes, std::string& error);
// Starts the products, and after them the outputs that need the strict order. Does not wait.
bool RunFastJobs(const std::vector<FastJob>& jobs, std::string& error);
// Puts `count` inputs of `cols` reals in the order of the layout: digits and scales, reals, or both (null: not that one).
bool PlaceFastInputs(const float* from, const FastLayout& layout, uint32_t cols, uint32_t count, const FastInput& to, uint32_t* wrong, std::string& error);
// settled: grows by the outputs added again. lost: a list was too short, and the products since the last wait must be done by DeviceKernels.h.
bool WaitFast(uint64_t* settled, bool& lost, std::string& error);
