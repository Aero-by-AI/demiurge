#pragma once
#include <string>
#ifdef __linux__
#include <cstdlib>
#include <dlfcn.h>
#include <limits.h>
#endif

// With an explicitly invoked ELF loader, /proc/self/exe names the loader.
inline std::string EnginePath()
{
#ifdef __linux__
    Dl_info image{};
    char path[PATH_MAX];
    if (dladdr(reinterpret_cast<const void*>(&EnginePath), &image) && image.dli_fname
        && realpath(image.dli_fname, path))
        return path;
#endif
    return "/proc/self/exe";
}
