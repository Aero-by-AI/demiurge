#include "CardLink.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Same term order as the strict Q8_0 CPU product. Every result is final;
// the host's list of rows needing a second pass therefore stays empty.
__device__ double StrictRow(const unsigned char* w, const signed char* digits,
                            const float* scales, unsigned blocks)
{
    double total = 0;
    for (unsigned b = 0; b < blocks; ++b, w += 34) {
        float scale = __half2float(*reinterpret_cast<const __half*>(w)) * scales[2 * b];
        const signed char* q = reinterpret_cast<const signed char*>(w + 2);
        for (unsigned j = 0; j < 32; ++j)
            total = fma(double(scale), double(int(q[j]) * int(digits[32 * b + j])), total);
    }
    return total;
}

__global__ void StrictRows(const unsigned char* weights, const signed char* digits,
                           const float* scales, float* output, unsigned rows, unsigned blocks)
{
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows)
        output[row] = float(StrictRow(weights + size_t(row) * blocks * 34, digits, scales, blocks));
}

// A wave computes one Q8 row. The 32 signed-byte products fit in int.
// Publish the parallel result only when both ends of a conservative bound
// round to the same float. Ambiguous rows use the existing serial calculation.
__global__ void WaveRows(const unsigned char* weights, const signed char* digits,
                         const float* scales, float* output, unsigned rows, unsigned blocks)
{
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    if (row >= rows) return;
    const unsigned char* base = weights + size_t(row) * blocks * 34;
    double sum = 0, bound = 0;
    for (unsigned b = lane; b < blocks; b += 32) {
        const unsigned char* w = base + size_t(b) * 34;
        float scale = __half2float(*reinterpret_cast<const __half*>(w)) * scales[2*b];
        const signed char* q = reinterpret_cast<const signed char*>(w+2);
        int dot = 0;
        for (unsigned j = 0; j < 32; ++j) dot += int(q[j]) * int(digits[b*32+j]);
        sum = fma(double(scale), double(dot), sum);
        bound += fabs(double(scale)) * double(scales[2*b+1]);
    }
    for (unsigned step=16; step; step/=2) {
        sum += __shfl_down(sum, step, 32);
        bound += __shfl_down(bound, step, 32);
    }
    if (lane != 0) return;
    // At most 4096 ordered additions and 9 parallel additions. 2^-39
    // leaves slack for both sums and the rounding of the bound itself.
    const double margin = bound * 0x1p-39;
    float lo = float(sum-margin), hi = float(sum+margin);
    if (isfinite(bound) && __float_as_uint(lo)==__float_as_uint(hi)) output[row]=float(sum);
    else output[row]=StrictRow(base,digits,scales,blocks);
}

static int rowsTag, strictTag;

static int Function(void** result, void*, const char* name)
{
    if (!strcmp(name, "output_rows")) *result = &rowsTag;
    else if (!strcmp(name, "output_strict")) *result = &strictTag;
    else return hipErrorInvalidValue;
    return hipSuccess;
}

static int Launch(void* function, unsigned gx, unsigned gy, unsigned gz, unsigned bx,
                  unsigned by, unsigned bz, unsigned shared, void* stream, void** args, void** extra)
{
    if (gy != 1 || gz != 1 || by != 1 || bz != 1 || shared || extra) return hipErrorInvalidValue;
    if (function == &strictTag) return hipSuccess;
    if (function != &rowsTag || !bx || !gx) return hipErrorInvalidValue;
    auto addr = [&](unsigned i) { return *static_cast<CardAddress*>(args[i]); };
    unsigned blocks = *static_cast<unsigned*>(args[5]);
    auto w = reinterpret_cast<const unsigned char*>(addr(0));
    auto x = reinterpret_cast<const signed char*>(addr(1));
    auto scales = reinterpret_cast<const float*>(addr(2));
    auto y = reinterpret_cast<float*>(addr(3));
    // Large vocabulary outputs benefit from cooperative reads. Keep short linear products serial per row.
    if (gx >= 65536 && blocks <= 128)
        hipLaunchKernelGGL(WaveRows, dim3(1+(gx-1)/4), dim3(128), 0, static_cast<hipStream_t>(stream),
                           w, x, scales, y, gx, blocks);
    else
        hipLaunchKernelGGL(StrictRows, dim3(1+(gx-1)/128), dim3(128), 0, static_cast<hipStream_t>(stream),
                           w, x, scales, y, gx, blocks);
    return hipGetLastError();
}

extern "C" bool DemiOpenHipV1(CardLink* link, size_t size, char* why, size_t capacity)
{
    if (size != sizeof(*link)) { snprintf(why, capacity, "incompatible CardLink"); return false; }
    hipError_t rc = hipSetDevice(0);
    hipFuncAttributes attr{};
    if (rc == hipSuccess) rc = hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(StrictRows));
    if (rc != hipSuccess) { snprintf(why, capacity, "%s", hipGetErrorString(rc)); return false; }
    link->setContext = [](void*) -> int { return hipSetDevice(0); };
    link->getFree = [](size_t* free, size_t* total) -> int { return hipMemGetInfo(free, total); };
    link->allocate = [](CardAddress* address, size_t bytes) -> int {
        void* ptr = nullptr;
        auto status = hipMalloc(&ptr, bytes);
        *address = reinterpret_cast<CardAddress>(ptr);
        return status;
    };
    link->release = [](CardAddress address) -> int { return hipFree(reinterpret_cast<void*>(address)); };
    link->allocateHost = [](void** p, size_t n, unsigned f) -> int { return hipHostMalloc(p,n,f); };
    link->copyIn = [](CardAddress dst, const void* src, size_t n) -> int { return hipMemcpy(reinterpret_cast<void*>(dst), src, n, hipMemcpyHostToDevice); };
    link->copyOut = [](void* dst, CardAddress src, size_t n) -> int { return hipMemcpy(dst, reinterpret_cast<void*>(src), n, hipMemcpyDeviceToHost); };
    link->askStream = [](void* s) -> int { return hipStreamQuery(static_cast<hipStream_t>(s)); };
    link->waitStream = [](void* s) -> int { return hipStreamSynchronize(static_cast<hipStream_t>(s)); };
    link->sendLater = [](CardAddress dst, const void* src, size_t n, void* s) -> int {
        return hipMemcpyAsync(reinterpret_cast<void*>(dst),src,n,hipMemcpyHostToDevice,static_cast<hipStream_t>(s));
    };
    link->bringLater = [](void* dst, CardAddress src, size_t n, void* s) -> int {
        return hipMemcpyAsync(dst,reinterpret_cast<void*>(src),n,hipMemcpyDeviceToHost,static_cast<hipStream_t>(s));
    };
    link->fillWords = [](CardAddress dst, unsigned value, size_t words) -> int {
        return hipMemsetD32(reinterpret_cast<hipDeviceptr_t>(dst), value, words);
    };
    link->getFunction = Function;
    link->launch = Launch;
    link->open = true;
    return true;
}

// One wave per row; matrices are already in device memory. Each input column is
// shared by fanout consecutive matrices (gate/up for each selected expert).
__global__ void ResidentRows(const CardAddress* matrices, const unsigned char* digits,
                             const double* scales, float* out, unsigned rows,
                             unsigned blocks, unsigned fanout)
{
    const unsigned m = blockIdx.y, row = blockIdx.x * 4 + threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    if (row >= rows) return;
    const auto* base = reinterpret_cast<const unsigned char*>(matrices[m]) + size_t(row)*blocks*34;
    digits += size_t(m/fanout)*blocks*32;
    scales += size_t(m/fanout)*blocks;
    double sum = 0, magnitude = 0;
    // Eight lanes read one packed Q8 block together, four adjacent bytes per lane.
    // The sum of absolute integer products bounds every ordered partial sum.
    for (unsigned group=0; group<blocks; group+=4) {
        const unsigned b=group+lane/8;
        int dot=0, absolute=0;
        double scale=0;
        if(b<blocks) {
            const auto* w=base+b*34;
            const unsigned offset=4*(lane%8);
            unsigned q, x;
            __builtin_memcpy(&q,w+2+offset,4);
            __builtin_memcpy(&x,digits+b*32+offset,4);
            for(unsigned j=0;j<4;++j) {
                int term=(int(x&255)-127)*int(static_cast<signed char>(q&255));
                dot+=term; absolute+=abs(term);
                x>>=8; q>>=8;
            }
            scale=scales[b]*__half2float(*reinterpret_cast<const __half*>(w));
        }
        for(unsigned s=4;s;s/=2) {
            dot+=__shfl_down(dot,s,8);
            absolute+=__shfl_down(absolute,s,8);
        }
        if(lane%8==0) {
            sum=fma(scale,double(dot),sum);
            magnitude+=fabs(scale)*double(absolute);
        }
    }
    for (unsigned s=16;s;s/=2) {
        sum += __shfl_down(sum,s,32);
        magnitude += __shfl_down(magnitude,s,32);
    }
    if (lane) return;
    const double error = magnitude * 0x1p-39;
    const float lo=float(sum-error), hi=float(sum+error);
    if (!isfinite(magnitude) || __float_as_uint(lo)!=__float_as_uint(hi)) {
        sum=0;
        for(unsigned b=0;b<blocks;++b) {
            const auto* w=base+b*34;
            double scale=scales[b]*__half2float(*reinterpret_cast<const __half*>(w));
            for(unsigned j=0;j<32;++j)
                sum+=scale*((int(digits[b*32+j])-127)*int(static_cast<signed char>(w[2+j])));
        }
    }
    out[size_t(m)*rows+row]=float(sum);
}

// The same products with whole blocks for each lane (as WaveRows): a lane multiplies the 32 codes of a block by itself and
// the partial sums meet once, at the end, instead of after every 4 blocks. Rows shorter than a wave share it: `lanes` (the
// power of two that holds the blocks, at most 32) is the lanes of one row.
// Same result as ResidentRows: the parallel sum when it cannot round two ways, the ordered sum otherwise. The magnitude
// counts every product, also those that cancel inside a block. The bound has to cover the distance to the ordered sum of
// 32 * blocks items, not only the additions made here: it is the factor of CheckSum on the processor (terms * 2^-52).
__global__ void ResidentRowsWide(const CardAddress* matrices, const unsigned char* digits,
                                 const double* scales, float* out, unsigned rows,
                                 unsigned blocks, unsigned fanout, unsigned lanes)
{
    const unsigned m = blockIdx.y, wave = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned row = wave * (32 / lanes) + lane / lanes, sub = lane % lanes;
    const bool live = row < rows;
    const unsigned char* base = nullptr;
    double sum = 0, magnitude = 0;
    if (live) {
        base = reinterpret_cast<const unsigned char*>(matrices[m]) + size_t(row) * blocks * 34;
        digits += size_t(m / fanout) * blocks * 32;
        scales += size_t(m / fanout) * blocks;
        for (unsigned b = sub; b < blocks; b += lanes) {
            const unsigned char* w = base + size_t(b) * 34;
            int dot = 0, absolute = 0;
            for (unsigned k = 0; k < 32; k += 4) {
                unsigned q, x;
                __builtin_memcpy(&q, w + 2 + k, 4);
                __builtin_memcpy(&x, digits + size_t(b) * 32 + k, 4);
                for (unsigned j = 0; j < 4; ++j) {
                    int term = (int(x & 255) - 127) * int(static_cast<signed char>(q & 255));
                    dot += term; absolute += abs(term);
                    x >>= 8; q >>= 8;
                }
            }
            const double scale = scales[b] * __half2float(*reinterpret_cast<const __half*>(w));
            sum = fma(scale, double(dot), sum);
            magnitude += fabs(scale) * double(absolute);
        }
    }
    for (unsigned s = lanes / 2; s; s /= 2) {
        sum += __shfl_down(sum, s, lanes);
        magnitude += __shfl_down(magnitude, s, lanes);
    }
    // The ordered sum, when a row of this wave needs it. Every lane of the row makes its products, which can be done side
    // by side, and the additions stay in the order of RunStrictDigits: block by block, item by item. The whole wave walks
    // together, so the exchanges between lanes are defined; only the rows that asked take the result.
    const double error = magnitude * (double(blocks) * 0x1p-47);
    const float lo = float(sum - error), hi = float(sum + error);
    const int need = live && (!isfinite(sum) || !isfinite(error) || __float_as_uint(lo) != __float_as_uint(hi));
    const int mine = __shfl(need, int(lane - sub), 32);
    int any = mine;
    for (unsigned s = 16; s; s /= 2) any |= __shfl_xor(any, int(s), 32);
    if (any) {
        double ordered = 0;
        for (unsigned b = 0; b < blocks; ++b) {
            const unsigned char* w = live ? base + size_t(b) * 34 : nullptr;
            const double scale = live ? scales[b] * __half2float(*reinterpret_cast<const __half*>(w)) : 0.0;
            for (unsigned j = sub; j < 32; j += lanes) {
                const double term = live ? scale * ((int(digits[size_t(b) * 32 + j]) - 127) * int(static_cast<signed char>(w[2 + j]))) : 0.0;
                for (unsigned i = 0; i < lanes; ++i)
                    ordered += __shfl(term, int(lane - sub + i), 32);
            }
        }
        if (mine) sum = ordered;
    }
    if (live && !sub) out[size_t(m) * rows + row] = float(sum);
}

// DEMI_ROWS_OLD=1: the kernel of before (ResidentRows), to compare and to go back.
static const bool g_rowsOld = []() { const char* v = getenv("DEMI_ROWS_OLD"); return v && !strcmp(v, "1"); }();

static void LaunchRows(const CardAddress* matrices, const unsigned char* digits, const double* scales, float* out,
                       unsigned rows, unsigned blocks, unsigned fanout, unsigned n)
{
    if (g_rowsOld) {
        hipLaunchKernelGGL(ResidentRows, dim3(1 + (rows - 1) / 4, n), dim3(128), 0, 0, matrices, digits, scales, out, rows, blocks, fanout);
        return;
    }
    unsigned lanes = 1;
    while (lanes < blocks && lanes < 32) lanes *= 2;
    const unsigned waves = 1 + (rows - 1) / (32 / lanes); // Written so that no count of rows overflows.
    hipLaunchKernelGGL(ResidentRowsWide, dim3(1 + (waves - 1) / 4, n), dim3(128), 0, 0, matrices, digits, scales, out, rows, blocks, fanout, lanes);
}

// Optional extension to the V1 module. One synchronous call owns its scratch
// until all device accesses have completed, including on a failed copy.
extern "C" int DemiResidentRowsV1(const CardAddress* matrices, unsigned n, unsigned rows,
                                  unsigned cols, unsigned fanout, const unsigned char* digits,
                                  const double* scales, float* out)
{
    if (!n || n>65535 || !rows || !cols || cols>4096 || cols%32 || !fanout || n%fanout)
        return hipErrorInvalidValue;
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    static unsigned char* scratch=nullptr;
    static size_t capacity=0;
    size_t addresses=size_t(n)*sizeof(CardAddress), input=size_t(n/fanout)*cols;
    size_t scaleBytes=input/32*sizeof(double), output=size_t(n)*rows*sizeof(float);
    size_t need=addresses+input+scaleBytes+output;
    if (need>capacity) {
        unsigned char* next=nullptr;
        if(hipMalloc(&next,need)!=hipSuccess) return hipErrorOutOfMemory;
        if(scratch) (void)hipFree(scratch);
        scratch=next; capacity=need;
    }
    auto* d=scratch+addresses;
    auto* s=reinterpret_cast<double*>(d+input);
    auto* y=reinterpret_cast<float*>(d+input+scaleBytes);
    auto rc=hipMemcpy(scratch,matrices,addresses,hipMemcpyHostToDevice);
    if(rc==hipSuccess) rc=hipMemcpy(d,digits,input,hipMemcpyHostToDevice);
    if(rc==hipSuccess) rc=hipMemcpy(s,scales,scaleBytes,hipMemcpyHostToDevice);
    if(rc==hipSuccess) {
        LaunchRows(reinterpret_cast<const CardAddress*>(scratch),d,s,y,rows,cols/32,fanout,n);
        rc=hipGetLastError();
    }
    if(rc==hipSuccess) rc=hipMemcpy(out,y,output,hipMemcpyDeviceToHost);
    if(rc!=hipSuccess) (void)hipDeviceSynchronize();
    return rc;
}
