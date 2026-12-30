# What came from Project Maya

- **Project:** https://github.com/mw00/project-maya, commit `db0d0a23bd89298e04249e95fef00c9a44aa09bc` (28 December 2026, v1.2.45). We keep an untouched copy of it, outside this repository.
- **License of `src/qwen4moe/`, with its tests and documents:** Project Maya Attribution License 1.0 (text in `src/qwen4moe/LICENSE`). It allows modifying the code and keeping it closed. `include/maya/hip_compat/` is MIT.
- **What it asks of a derived work, translations included:**
  - keep the copyright notice, the permission and the sentence below in every copy of a substantial part;
  - **if it is distributed, published or offered to others, also over the network:** the sentence goes in the first section of the README and on the main page of the site, in the interface where the program describes itself, and in the notes of each version that brings or changes these parts;
  - do not say that these parts were written by us.
- **Sentence, not to be altered (it may be translated):** Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

Every file of ours with code from there has at the top: `Copyright (c) 2026 Peasant Smith`, the name of the license and the file it came from.

| Our file | From which file and function | What changed |
|---|---|---|
| `src/maya/LICENSE` | `src/qwen4moe/LICENSE` | nothing |
| `src/maya/q4_exact.h`, `src/maya/q4_gpu_caps.h` | `src/qwen4moe/`, same names | nothing (exact copy; here only because the base includes them) |
| `src/maya/gpu/q4_gpu.h`, `src/maya/gpu/q4_gpu_emu.h` | `src/qwen4moe/gpu/`, same names | nothing (exact copy): base of the kernels and emulator without a card |
| `src/FastRows.h` | design of `gpu/q4k_dec_mm.h` (`q4k_dec_q8_0_w1_hip`) and of `gpu/q4k_gemvf.h` (`q4f_plan_of`) | written by us: order of the weights, exact sum, margin and list. Theirs: one wave per row or more, reads of 16 bytes straight from memory, several waves on the long rows |

**Nothing of ours was erased:** the first path of the card is still in `src/DeviceRows.h`, `src/DeviceKernels.h`, `src/Device.h` and `tests/test_device.cpp`.
