# lelikkk-engine

A fork of [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) tuned for one machine: a Windows 11 laptop with an **RTX 4050 6 GiB**, **16 GiB of RAM** and an **Intel Core i7-13620H**, running **Qwen4-35B-A3B**.

This fork adds a `qwen4-4050` build preset locked to `sm_89` / `qwen4exp` only, ready-made configs in [`configs/`](configs/), and two engine fixes for this card class. Everything else is upstream Basalt-Ada.

## Download

Download the Windows x64 archive from [Releases](https://github.com/kester4/lelikkk-engine/releases), unpack it, and install the server dependencies:

```powershell
uv sync --locked
.\bin\basalt.exe doctor
```

Requirements: NVIDIA driver R580 or newer, CUDA 13 toolkit (cuBLAS 13), and `uv`. Put `cublas64_13.dll` and `cublasLt64_13.dll` on `PATH` or beside `basalt.exe`. `doctor` must report no errors before serving.

## Download the packs

The packs are about 23-25 GiB each. Keep them on the fast NVMe drive: the configs use `ple-io direct`, which reads the 10.73 GiB n-gram table from disk at run time.

| Pack | Hugging Face | File |
|---|---|---|
| NVFP4 (best quality) | [jesdga/Qwen4-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) | `Qwen4-35B-A3B-NVFP4.basalt` |
| STQ 2.500 bpw (in-between) | [florian862-art/Qwen4-35B-A3B-STQ-Basalt](https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt) | `Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt` |
| STQ 2.000 bpw (fastest) | [florian862-art/Qwen4-35B-A3B-STQ-Basalt](https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt) | `Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt` |

```powershell
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
uv tool run --from huggingface-hub hf download florian862-art/Qwen4-35B-A3B-STQ-Basalt Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt --local-dir models
uv tool run --from huggingface-hub hf download florian862-art/Qwen4-35B-A3B-STQ-Basalt Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt --local-dir models
```

## Free the memory first

16 GiB of RAM is the bottleneck: the engine needs most of it for the page-locked expert arena (capped at 45% of RAM) plus streamed KV. Close background apps (browsers, Steam, Discord, updaters) and keep only the terminal and the chat tab open. Put the display on the Intel iGPU if you can, so the desktop does not take VRAM from the RTX 4050's 6 GiB; if it must stay on the dGPU, expect a smaller expert cache.

## Run a config

Check a config against the built binary without loading the model, then start it:

```powershell
.\bin\basalt.exe config check configs\qwen4-nvfp4-6gb.json
.\bin\basalt.exe serve --config configs\qwen4-nvfp4-6gb.json --open
```

Configs in `configs/` (all single conversation, `max-running 1`):

| Config | Pack | Context | KV |
|---|---|---|---|
| `qwen4-nvfp4-6gb.json` | NVFP4 | 131,072 | nvfp4, fully resident |
| `qwen4-stq25-6gb.json` | STQ 2.500 bpw | 262,144 | nvfp4, 32,768 resident, rest streamed |
| `qwen4-stq2-6gb.json` | STQ 2.000 bpw | 262,144 | nvfp4, 32,768 resident, rest streamed |
| `qwen4-stq2-6gb-longctx.json` | STQ 2.000 bpw | 262,144 | nvfp4, 20,480 resident (the minimum), rest streamed; no vision |

The NVFP4 config trades context for speed: its whole KV cache stays in VRAM, so decode never pays the pinned-RAM streaming cost. The STQ configs stream KV past a resident window to keep the expert cache whole. All use nvfp4 KV, which halves KV memory against int8 and avoids the int8 prompt-union crash on long sm_89 prompts (upstream issue #273).

## Test / compare speeds

Run the decode fixtures and prefill depths for one config at a time, cold, in the same session:

```powershell
.\bin\basalt-bench.exe --config configs\qwen4-stq2-6gb.json -t conv,struct,prose -p 16384,65536
```

Record the GPU power limit with every number (`nvidia-smi --query-gpu=power.limit`); laptop power limits come from the BIOS/firmware, not the engine. The first run of a config is cold and writes a learned expert profile to `configs/profiles/`; repeat runs use it.

## Engine changes in this fork

Two dispatch changes, both restoring or extending existing paths (no kernel, quantization path, drafter or default was rewritten):

1. **GDN projections on sm_89** (`src/models/qwen4exp/decode/verify/record_gdn.cpp`, upstream issue #298). Solo verify windows below sm_90 run qkv alone and z beside it on the side stream again, as before the v0.12.0 rebase dropped the condition.
2. **Size-matched adaptive swaps** (`src/models/qwen4exp/serve/tier_rank.hpp`, `tiers.cpp`, upstream issue #321). STQ/EXL3 packs differ in expert size inside a layer, so `SwapRanker::sized` now matches a wanted expert to the least-used slot that fits it instead of dropping the swap. Covered by `qwen4exp_tier_rank_test`.

Full budgets, tuning candidates and verification notes: [`docs/4050-qwen4.md`](docs/4050-qwen4.md).

## Build from source

Requirements: CMake 3.30+, Visual Studio 2022 with the C++ workload and MSVC 19.44+, CUDA 13 toolkit. The preset locks the CUDA architecture to `sm_89` and the model set to `qwen4exp`:

```powershell
cmake --preset qwen4-4050
cmake --build --preset qwen4-4050
.\bin\basalt.exe doctor
```

## Credits

Upstream: [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) by KurrynDev13 and contributors, itself a fork of [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (`jesdga95`). Packs: [jesdga](https://huggingface.co/jesdga) (NVFP4) and [florian862-art](https://huggingface.co/florian862-art) (STQ). Licence: MIT, see [LICENSE](LICENSE).
