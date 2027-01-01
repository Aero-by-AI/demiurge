#pragma once
#include "EnginePath.h"
// The NVIDIA card, by the driver alone: libcuda is opened while the program runs, so nothing of CUDA is needed to compile, and
// a computer without the card runs the same program. Off until OpenCardLink.

#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include <string>

#ifdef __linux__
#include <dlfcn.h>
#include <unistd.h>
#include <limits.h>
#endif

typedef unsigned long long CardAddress;

using ResidentRowsFn = int(*)(const CardAddress*,unsigned,unsigned,unsigned,unsigned,const unsigned char*,const double*,float*);
inline ResidentRowsFn g_residentRows=nullptr;

struct CardLink
{
	void* context = nullptr;
	void* module = nullptr;
	int (*setContext)(void*) = nullptr;
	int (*getFree)(size_t*, size_t*) = nullptr;
	int (*allocate)(CardAddress*, size_t) = nullptr;
	int (*release)(CardAddress) = nullptr;
	int (*allocateHost)(void**, size_t, unsigned) = nullptr;
	int (*copyIn)(CardAddress, const void*, size_t) = nullptr;
	int (*copyOut)(void*, CardAddress, size_t) = nullptr;
	int (*askStream)(void*) = nullptr;
	int (*waitStream)(void*) = nullptr;
	int (*sendLater)(CardAddress, const void*, size_t, void*) = nullptr; // From memory of allocateHost; done when the stream gets there.
	int (*bringLater)(void*, CardAddress, size_t, void*) = nullptr;
	int (*fillWords)(CardAddress, unsigned, size_t) = nullptr;
	int (*getFunction)(void**, void*, const char*) = nullptr;
	int (*launch)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**) = nullptr;
	bool open = false;
};

inline CardLink& GetCardLink()
{
	static CardLink* link = new CardLink;
	return *link;
}

// Every thread that talks to the card says so once.
inline bool EnterCard()
{
	static thread_local bool inside = false;
	CardLink& link = GetCardLink();
	if (!inside)
		inside = link.open && link.setContext(link.context) == 0;
	return inside;
}

inline bool OpenCudaLink(const std::string& kernels, std::string& error)
{
#ifdef __linux__
	CardLink& link = GetCardLink();
	void* library = dlopen("libcuda.so.1", RTLD_NOW);
	if (!library)
		library = dlopen("/usr/lib/wsl/lib/libcuda.so.1", RTLD_NOW);
	if (!library)
	{
		const char* why = dlerror();
		error = why ? why : "no libcuda";
		return false;
	}
	bool found = true;
	auto find = [&](auto& function, const char* name)
	{
		function = (std::decay_t<decltype(function)>)dlsym(library, name);
		if (!function && found)
			error = std::string("libcuda has no ") + name;
		found = found && function;
	};
	int (*start)(unsigned);
	int (*getDevice)(int*, int);
	int (*createContext)(void**, unsigned, int);
	int (*load)(void**, const void*, unsigned, int*, void**);
	find(start, "cuInit");
	find(getDevice, "cuDeviceGet");
	find(createContext, "cuCtxCreate_v2");
	find(load, "cuModuleLoadDataEx");
	find(link.setContext, "cuCtxSetCurrent");
	find(link.getFree, "cuMemGetInfo_v2");
	find(link.allocate, "cuMemAlloc_v2");
	find(link.release, "cuMemFree_v2");
	find(link.allocateHost, "cuMemHostAlloc");
	find(link.copyIn, "cuMemcpyHtoD_v2");
	find(link.copyOut, "cuMemcpyDtoH_v2");
	find(link.askStream, "cuStreamQuery");
	find(link.waitStream, "cuStreamSynchronize");
	find(link.sendLater, "cuMemcpyHtoDAsync_v2");
	find(link.bringLater, "cuMemcpyDtoHAsync_v2");
	find(link.fillWords, "cuMemsetD32_v2");
	find(link.getFunction, "cuModuleGetFunction");
	find(link.launch, "cuLaunchKernel");
	if (!found)
		return false;
	int device = 0, code = start(0);
	if (code == 0)
		code = getDevice(&device, 0);
	if (code == 0)
		code = createContext(&link.context, 1, device); // 1: the thread that waits spins. The waits are short.
	if (code != 0)
	{
		error = "the card did not open, code " + std::to_string(code);
		return false;
	}
	static char log[4096];
	int names[2] = { 5, 6 }; // The errors of the kernels, and the room for them.
	void* values[2] = { log, (void*)(uintptr_t)sizeof(log) };
	code = load(&link.module, kernels.c_str(), 2, names, values);
	if (code != 0)
	{
		error = "the kernels did not build, code " + std::to_string(code) + ": " + log;
		return false;
	}
	link.open = true;
	return true;
#else
	error = "the card is only used on Linux";
	return false;
#endif
}

// Optional ROCm module beside the executable. NVIDIA and CPU installations do
// not acquire a link-time dependency on the HIP runtime.
inline bool OpenCardLink(const std::string& kernels, std::string& error)
{
    const char* env = std::getenv("CARD_BACKEND");
    std::string backend = env && *env ? env : "auto";
    if (backend == "cuda" || backend == "auto") {
        if (OpenCudaLink(kernels, error)) return true;
        if (backend == "cuda") return false;
    } else if (backend != "hip") {
        error = "CARD_BACKEND must be auto, cuda, or hip";
        return false;
    }
#ifdef __linux__
    char exe[PATH_MAX];
    if (!realpath(EnginePath().c_str(), exe)) { error = "cannot locate the HIP module"; return false; }
    std::string path(exe);
    path.replace(path.rfind('/') + 1, std::string::npos, "libdemi_hip.so");
    void* library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    std::string prefix = backend == "auto" ? error + "; HIP: " : "HIP: ";
    if (!library) { error = prefix + dlerror(); return false; }
    using Open = bool (*)(CardLink*, size_t, char*, size_t);
    auto open = reinterpret_cast<Open>(dlsym(library, "DemiOpenHipV1"));
    char why[256] = "missing DemiOpenHipV1";
    CardLink hip{};
    if (open && open(&hip, sizeof(hip), why, sizeof(why))) {
        GetCardLink() = hip;
        g_residentRows=reinterpret_cast<ResidentRowsFn>(dlsym(library,"DemiResidentRowsV1"));
        error.clear();
        return true;
    }
    error = prefix + why;
    dlclose(library);
#else
    error = "GPU backends require Linux or WSL";
#endif
    return false;
}

inline uint64_t GetCardFree()
{
	size_t left = 0, whole = 0;
	return EnterCard() && GetCardLink().getFree(&left, &whole) == 0 ? left : 0;
}
