# O que veio do Project Maya

- **Projeto:** https://github.com/mw00/project-maya, commit `db0d0a23bd89298e04249e95fef00c9a44aa09bc` (28/12/2026, v1.2.45). Cópia intacta em `pesos/_rascunho/maya-fonte/project-maya`.
- **Licença de `src/qwen4moe/`, com testes e documentos:** Project Maya Attribution License 1.0 (texto em `src/qwen4moe/LICENSE`). Permite modificar e manter fechado. `include/maya/hip_compat/` é MIT.
- **O que ela cobra de um trabalho derivado, inclusive tradução:**
  - manter o aviso de copyright, a permissão e a frase abaixo em toda cópia de parte substancial;
  - **se for distribuído, publicado ou oferecido a outros, inclusive pela rede:** a frase na primeira seção do README e na página principal do site, na interface onde o programa se descreve, e nas notas de cada versão que traga ou mude essas partes;
  - não dizer que essas partes foram escritas por nós.
- **Frase, sem alterar (pode traduzir):** Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

Todo arquivo nosso com código de lá leva no topo: `Copyright (c) 2026 Peasant Smith`, o nome da licença e o arquivo de origem.

| Nosso arquivo | De qual arquivo e função | O que mudou |
|---|---|---|
| `src/maya/LICENSE` | `src/qwen4moe/LICENSE` | nada |
| `src/maya/q4_exact.h`, `src/maya/q4_gpu_caps.h` | `src/qwen4moe/`, mesmos nomes | nada (cópia exata; só porque a base os inclui) |
| `src/maya/gpu/q4_gpu.h`, `src/maya/gpu/q4_gpu_emu.h` | `src/qwen4moe/gpu/`, mesmos nomes | nada (cópia exata): base dos núcleos e emulador sem placa |
| `src/FastRows.h` | desenho de `gpu/q4k_dec_mm.h` (`q4k_dec_q8_0_w1_hip`) e de `gpu/q4k_gemvf.h` (`q4f_plan_of`) | escrito por nós: ordem dos pesos, conta exata, margem e lista. Deles: uma onda por linha ou mais, leituras de 16 bytes direto da memória, várias ondas nas linhas longas |

**Nada nosso foi apagado:** o primeiro caminho da placa continua em `src/DeviceRows.h`, `src/DeviceKernels.h`, `src/Device.h` e `tests/test_device.cpp`.
