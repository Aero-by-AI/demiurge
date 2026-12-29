// LoadSome of Wide.h: every count of lanes, at the very end of a page that has nothing readable after it.
#include <sys/mman.h>
#include <cstdio>
#include "../../direct_query_fast/Wide.h"

int main()
{
#ifdef DQ_WIDE_PAIRS
	char* page = (char*)mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (page == MAP_FAILED || mprotect(page + 4096, 4096, PROT_NONE))
		return 2;
	int wrong = 0;
	for (int count = 0; count <= 16; count++)
	{
		float* x = (float*)(page + 4096) - count, got[16];
		for (int i = 0; i < count; i++)
			x[i] = (float)(i + 1);
		wide::Real v = _mm512_maskz_loadu_ps((__mmask16)((1u << count) - 1), x);
		_mm256_storeu_ps(got, v.a);
		_mm256_storeu_ps(got + 8, v.b);
		for (int i = 0; i < 16; i++)
			wrong += got[i] != (i < count ? (float)(i + 1) : 0.0f);
	}
	printf("LOADSOME\t%d wrong\n", wrong);
	return wrong != 0;
#endif
}
