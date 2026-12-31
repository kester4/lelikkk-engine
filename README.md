<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-ada-lockup-dark.png"><img src="assets/basalt-ada-lockup-light.png" alt="Basalt-Ada" width="460"></picture></p>

**Basalt-Ada** is a fork of [Basalt](https://github.com/jesdga95/basalt) for NVIDIA Ada Lovelace GPUs (`sm_89`, including the RTX 40 series). Run language models locally on Linux or Windows x64, chat in your browser, or connect a client through the OpenAI- and Anthropic-compatible APIs.

This fork (`lelikkk-engine`) is tuned for one machine: a Windows 11 laptop with an RTX 4050 6 GiB, 16 GiB of RAM and an Intel Core i7-13620H, running Qwen4-35B-A3B. It adds a `qwen4-4050` build preset, ready-made configs in [`configs/`](configs/) and two engine fixes for this card class. See [RTX 4050 laptop](#rtx-4050-laptop) below and [`docs/4050-qwen4.md`](docs/4050-qwen4.md) for the details.

<p align="center"><img src="docs/img/basalt-ada-console.gif" alt="Basalt-Ada running Qwen4 on an RTX 4070 SUPER. The console tracks decode speed, prompt processing and expert activity as the reply streams." width="900"><br>
  <em>Qwen4-35B-A3B GSQ-RCO IQ3_XXS · RTX 4070 SUPER · 220 W power limit · Experts in VRAM and RAM</em>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> · <a href="#models">Models</a> · <a href="#documentation">Documentation</a> · <a href="https://github.com/KurrynDev13/Basalt-Ada/issues">Issues</a> · <a href="https://github.com/KurrynDev13/Basalt-Ada/pulls">Pull requests</a>
</p>

<p align="center">
  <a href="https://github.com/sponsors/KurrynDev13"><img src="assets/donate/github.svg" height="44" alt="Sponsor on GitHub"></a>
  <a href="https://ko-fi.com/kurryndev13"><img src="assets/donate/kofi.svg" height="44" alt="Support on Ko-fi"></a>
  <a href="https://paypal.me/RhymnoOrioque"><img src="assets/donate/paypal.svg" height="44" alt="Donate on PayPal"></a>
</p>

## Running on Ada

- **GPU support.** The main GPU must be Ada. The fork includes `sm_89` CUDA kernels for quantized prompt processing and decoding.
- **Expert placement.** Supported mixture-of-experts models can use system RAM or [peer GPUs](docs/configuration/gpus.md) for experts that don't fit on the main card. Build with `-DPEER_AMPERE=ON` to use Ampere peers for experts.
- **Long context.** On Qwen4 and Qwen3.8-Flash-Next, `--kv k8v4` stores keys in 8 bits and values in 4 bits. Use [`--kv-resident`](docs/configuration/index.md) to limit how much of the cache stays in VRAM.
- **Memory management.** On cards with up to 16 GiB of VRAM, the Qwen4 MTP drafter caches frequently used RAM experts on the GPU. Between requests, [`POST /v1/trim`](docs/api.md) can move conversations to disk and release RAM.

## Requirements

- Linux x86-64 with AVX2 or Windows 10 1903+ x64, an Ada GPU and enough system RAM for any offloaded experts.
- NVIDIA driver R580 or newer and cuBLAS 13. The CUDA 13 toolkit includes cuBLAS.
- For source builds, install the CUDA toolkit, CMake 3.24+ (3.30+ for presets), Ninja and either GCC 13+ on Linux or Visual Studio 2022 with the C++ workload and MSVC 19.44+ on Windows.

## Quick start

### Install or build

**Prebuilt binaries.** Unpack the Linux or Windows x64 archive from [Basalt-Ada releases](https://github.com/KurrynDev13/Basalt-Ada/releases). In the extracted folder, use [uv](https://docs.astral.sh/uv/getting-started/installation/) to install the server dependencies.

```sh
uv sync --locked
```

Linux archives require glibc 2.38 and `GLIBCXX_3.4.32`. On older distributions, build from source.
On Windows, put `cublas64_13.dll` and `cublasLt64_13.dll` on `PATH` or beside `basalt.exe`. See [archive dependencies](docs/platforms.md#release-archives) for installation details.

**From source.** On Windows, use a Visual Studio x64 developer shell. The build creates the server's Python environment and downloads uv if needed.

```sh
git clone https://github.com/KurrynDev13/Basalt-Ada
cd Basalt-Ada
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=all
cmake --build build
```

To build just Qwen4 and Flash-Next, replace `-DBASALT_MODELS=all` with `-DBASALT_MODELS=qwen4exp`. See [building](docs/building.md) for other options.

### Check your machine

Run `bin/basalt doctor` on Linux or `.\bin\basalt.exe doctor` in PowerShell. It checks the driver, GPU, cuBLAS, Python packages and default port. If you use a [configuration file](docs/configuration/index.md), add `--config basalt_config.json` to check its model paths and port.

### Start a model

From the Basalt-Ada folder, download the [Qwen4 NVFP4 pack](docs/models/qwen4-35b-a3b.md), or use a [model](#models) you already have.

```sh
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

`uv tool run` runs the Hugging Face CLI in a separate Python environment. If CMake fetched `uv` during a source build,
replace `uv` in the command with the executable path printed after `made by` in the configure output. Quote the path if it
contains spaces. In PowerShell, use `& "<path-to-uv.exe>" tool run ...`.

Start the server with `--open` to launch the web console in your default browser.

```sh
bin/basalt serve models/Qwen4-35B-A3B-NVFP4.basalt --alias qwen4 --kv int8 --open
```

In PowerShell, use `.\bin\basalt.exe` in place of `bin/basalt`. Once the model loads, open **Chat** at [127.0.0.1:8080](http://127.0.0.1:8080/) to send a message. Under **Console**, select **Slots** to see the live view in the GIF. Clients can check the `loaded` field at [`/health`](http://127.0.0.1:8080/health).

### Try the API

Send a message to the OpenAI-compatible endpoint from a second terminal.

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

In PowerShell, run the following command.

```powershell
$body = '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

See [configuration](docs/configuration/index.md) and [example configurations](docs/configuration/examples.md) for other context sizes and multi-GPU setups.
The server's own API reference is at `/openapi.json`, rendered as Swagger UI at `/docs` and ReDoc at `/redoc` ([api](docs/api.md)).

## RTX 4050 laptop

For the RTX 4050 6 GiB / 16 GiB laptop above. Windows 11, NVIDIA driver R580 or newer, CUDA 13 toolkit (cuBLAS 13) and Visual Studio 2022 with the C++ workload. Put `cublas64_13.dll` and `cublasLt64_13.dll` on `PATH` or beside `basalt.exe`.

### Build

The preset locks the CUDA architecture to `sm_89` and the model set to `qwen4exp`, so a build meant for another card cannot be produced by mistake:

```powershell
cmake --preset qwen4-4050
cmake --build --preset qwen4-4050
.\bin\basalt.exe doctor
```

`doctor` must report no errors before serving.

### Download the packs

The packs are about 23-25 GiB each. Keep them on the fast NVMe drive (the `ple-io direct` configs read the 10.73 GiB n-gram table from disk at run time):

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

### Run and test a config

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

To compare speeds, build `basalt-bench` too (`cmake --build --preset qwen4-4050 --target basalt-bench`) and run the decode fixtures and prefill depths for one config at a time, cold, in the same session:

```powershell
.\bin\basalt-bench.exe --config configs\qwen4-stq2-6gb.json -t conv,struct,prose -p 16384,65536
```

Record the GPU power limit with every number (`nvidia-smi --query-gpu=power.limit`); laptop power limits come from the BIOS/firmware, not the engine. The first run of a config is cold and writes a learned expert profile to `configs/profiles/`; repeat runs use it.

### Free the memory first

This machine has 16 GiB of RAM and the engine needs most of it for the page-locked expert arena (capped at 45% of RAM) plus streamed KV. Close as many background apps as you can before starting — browsers, Steam, Discord, updaters — and keep only the terminal and the chat tab open. Put the display on the Intel iGPU if you can: the desktop then does not take VRAM from the RTX 4050's 6 GiB, which the expert cache needs. If the display has to stay on the dGPU, close the background apps instead and expect a smaller expert cache.

## Models

The default build includes all models below except the deprecated Qwen3.6-35B-A3B. To run an existing Qwen3.6 pack, [build from source](docs/building.md#building-only-some-models) with `-DBASALT_MODELS=qwen35moe`.

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DMTP, DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4.1-flash](docs/models/hy41-flash.md) | 1M | DFly2.1 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4.1-flash-Basalt) ([STQ](docs/models/hy41-flash.md#community-stq-packs)) | [precision](docs/precision/hy41-flash.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs), [STQ](docs/models/hy4-flash.md#community-stq-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [precision](docs/precision/mistral5.md) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) ([STQ](docs/models/museglimmer.md#stq-packs)) | [precision](docs/precision/museglimmer.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

Every model reads documents (PDF, text), and its drafter is on by default unless the table says otherwise.

STQ links point to smaller packs that use trellis quantization. See the [model comparison](docs/models/index.md) for supported pack formats, context limits, drafting options and multi-GPU configurations.

## Video

Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B and Muse Glimmer 1.5 can read video. Install [FFmpeg libraries](docs/platforms.md#ffmpeg-for-video) and start the server with `--vision dynamic`. See [video input](docs/running.md#video) for request examples and limits.

## Documentation

- **About** · [what Basalt is and who makes it](docs/about.md).
- **Run** · [running](docs/running.md), [metrics for sizing](docs/metrics.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Models** · [Model guides](docs/models/index.md), [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality** · [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop** · [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).
- **RTX 4050 laptop** · [Qwen4 on a 6 GiB RTX 4050](docs/4050-qwen4.md) with the `qwen4-4050` preset and ready configs in `configs/`.
- **Coding agents** · In a Basalt-Ada checkout, ask your agent to read [AGENTS.md](AGENTS.md) and follow [CONTRIBUTING.md](CONTRIBUTING.md) before changing or benchmarking Basalt.

## Credits

- **Upstream** · [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (`jesdga95`) and [contributors](https://github.com/jesdga95/basalt/graphs/contributors). [Project website](https://basaltllm.com) · [Discord](https://discord.gg/HMakYWw9G6).
- **Basalt-Ada contributors** · [KurrynDev13](https://github.com/KurrynDev13), [BenjaminBilbro](https://github.com/BenjaminBilbro), [briancappello](https://github.com/briancappello), [dunkman](https://github.com/dunkman), [akodoreign](https://github.com/akodoreign), [damien1141](https://github.com/damien1141), [chenwenqing550-source](https://github.com/chenwenqing550-source), [yusrmuttaqien](https://github.com/yusrmuttaqien), [raph559](https://github.com/raph559), and [BrilZliaN](https://github.com/BrilZliaN).
- **Code** · [Strata](https://github.com/Niko1221/Strata) (MIT), where Basalt started; [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models** · [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4.1-flash and Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), [Google](https://huggingface.co/google) (Gemma 4), [Mistral AI](https://huggingface.co/mistralai) (Mistral 5 Nano) and [Meta](https://huggingface.co/meta-models) (Muse Glimmer 1.5), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.
- **LPTune** · [LatentPort/latentport](https://github.com/LatentPort/latentport) (Apache-2.0),
  adapters [LPTune-Qwen4-35b-Efficient](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient)
  and [LPTune-Qwen3.8-27b-Efficient](https://huggingface.co/latentport/LPTune-Qwen3.8-27b-Efficient).

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) or
[sponsored](https://github.com/sponsors/jesdga95) the project.

## License

MIT, see [LICENSE](LICENSE).
