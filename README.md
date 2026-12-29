# AI Toolbox Cockpit

AI Toolbox Cockpit is a Textual terminal application for running a local AI workstation without memorising a different container workflow for every backend.

<p align="center">
  <img src="ai-toolbox-cockpit.gif" alt="Animated walkthrough of AI Toolbox Cockpit" width="960">
</p>

Choose the hardware platform once, then use one cockpit to:

- install, update, enter, and delete compatible Toolbx/Distrobox containers;
- manage llama.cpp, DS4, and Gufo GGUF files, R9V model packages, Halogen HGN bundles, Strata native packs, and Radiance containers;
- inspect vLLM Hugging Face repositories and cache state;
- download Loom's Inkling 2 Mini Q4 XL package and launch its native chat server with Disabled or DSpark speculative decoding;
- open ComfyUI's workflow-aware model manager;
- configure and launch llama.cpp, DS4, Gufo, Loom, R9V, vLLM, ComfyUI, Halogen Flash, Strata, or Radiance servers.

The cockpit does not pretend these backends are interchangeable. Each backend owns its model semantics, server form, validation, and command builder. Shared container behavior lives in one runtime layer.

Ciru's Qwen4-35B-A3B MASTERCLASS package is available under **Models → Loom**. Its Strix Halo profile selects the custom G4 weights, Q8 PLE, BF16 vision projector and MTP3, with eight serving rows, elastic backing and a 110 GB memory budget. The profile configures 1,048,576 tokens. The native test processed 1,046,574 uncached input tokens and generated 256. Chat clients can request high thinking with `reasoning_effort: "high"`.

GLM-5.3 Flash has a **Gorgon 192GB** profile under **Server → llama.cpp → ROCmFPX Vulkan**. Models offers the pinned cafonez Q5K-IQ3S four-shard bundle and the author-linked BF16 vision projector. The profile uses one GPU, one concurrent request, sampled maximum reasoning and plain decoding. Its 131,072-token default was exercised with 130,816 uncached input tokens and 256 generated tokens, with the vision projector loaded.

## Install

Install the current GitHub version in an isolated environment:

```bash
# Debian/Ubuntu: sudo apt install pipx
# Fedora: sudo dnf install pipx
# Arch: sudo pacman -S python-pipx
pipx ensurepath
```

```bash
pipx install git+https://github.com/kyuz0/ai-toolbox-cockpit.git
```

Run it with:

```bash
ai-toolbox-cockpit
```

Upgrade an existing pipx installation with:

```bash
pipx upgrade ai-toolbox-cockpit
```

The cockpit checks GitHub tags in the background at startup. When a newer version is available, it shows the exact command in a persistent update strip and provides an **Upgrade now** button that runs the pipx upgrade after confirmation.

Every non-workflow push to `main` runs `.github/workflows/auto-version.yml`. It generates a UTC CalVer version (`YYYY.M.D.HHMM`), updates `pyproject.toml`, commits the bump as `github-actions[bot]`, creates the matching `v<version>` tag, and pushes the commit and tag. Those tags are what the cockpit's update check compares against the installed pipx version.

For local development:

```bash
git clone https://github.com/kyuz0/ai-toolbox-cockpit.git
cd ai-toolbox-cockpit
pipx install --editable .
```

## AMD two-node USB4

The [Cockpit two-computer setup guide](docs/VLLM_AMD.md) explains LAN detection, automatic USB4 layouts, API-node/worker settings and start order. The [vLLM-AMD USB4 guide](https://github.com/kyuz0/amd-strix-halo-vllm-toolboxes/blob/main/docs/VLLM_AMD_USB4.md) covers the published toolbox image, native DeepSeek, full REAP25, Qwen3.8 Flash Next FP8 and GLM5.3 Flash NVFP4 preparation, pinned Engram/drafter downloads and two-node DSpark/MTP controls for two 192 GB gfx1151 systems.

The [Strix Halo Engine Lab guide](https://github.com/kyuz0/amd-strix-halo-toolboxes/blob/main/docs/STRIX_HALO_ENGINE_LAB.md) covers its pullable ROCm 10.1 toolbox, pinned DeepSeek Q2/U6/Trellis/DSpark assets for a Gorgon USB4 pair, and Qwen3.8 Flash Next GGUF/distillG MTP preparation and single-node serving. The experimental profiles use tested context defaults of 1M for DeepSeek and 262K for Qwen, with editable context and native concurrency/speculation controls.

## Intel B70 Qwen3.8 profiles

The [Intel B70 guide](docs/INTEL_B70.md) covers Qwen3.8 27B on one or two 32 GB cards and Flash Next on two cards. Cockpit provides named upstream vLLM, Intel Scaler, Trellis and Optimization Lab engines, the Vulkan/SYCL llama.cpp profiles, a patched Flash Next image, and Strata downloads/native preparation. Select the matching model and MTP configuration in Models and Server Mode.

## Image generation on Intel B70

[Install XeStrata and Qwen-Image-2.1-Turbo](docs/INTEL_B70.md#xestrata-image-generation-and-editing) for a local image generation and editing API.

## R9700 engines

The current R9V channel uses ROCm 10 with a 67,840-token context, one sequence, MTP-2 and disk-backed PLE for a 64 GB host. Install it from Toolboxes, then Download / Repair the curated package and Prepare PLE in Models. The earlier R9V channel remains available with its existing context settings. Current qualification covers text serving.

The [R9700 llama.cpp profiles](docs/R9700_LLAMA.md) include the one-card Qwen27 Q4XL baseline and four-card Flash Next Q4XL and DeepSeek V4 Flash Vision Q2XL configurations, with matching optional image projectors.

[Radiance 2.1](docs/RADIANCE.md) runs Qwen3.8-Flash-Next IQR-V4 on four R9700 GPUs, with MTP3, native 262K context and a tested single-user 1M YaRN extension. Its model manager downloads the revision-pinned `.rad` file.

GGZ14 has one toolbox entry with single-card and dual-card builds selected in Server Mode; Native vLLM FP8 retains its dual-card profile. Install their rolling channels from Toolboxes and choose the corresponding curated artifact in Models. MXFP4 preparation creates a separate checkpoint. DFlash2 uses a separate FP8 draft checkpoint and one sequence. Model directories are mounted read-only during serving.

## Inkling 2 Mini on Strix Halo

Update the llama.cpp ROCm 10.0 or Gufo toolbox from **Toolboxes**, then choose the matching **Inkling 2 Mini** entry in **Models**. llama.cpp offers the revision-pinned UD-Q4_K_XL (17.63 GB) and UD-Q8_K_XL (22.87 GB) files; Gufo downloads Q4XL with its matching DSpark sidecar (18.13 GB combined). These entries share the target files under `Inkling-2-Mini-GGUF`. For llama.cpp, select **Inkling 2 Mini — Q4XL / Q8XL — DSpark drafter** in Models to download the matching 0.50 GB Q8_0 sidecar. Use a build containing Inkling DSpark support; the tested b12789 ROCm 10.0 image was built on 26 November.

In **Server Mode**, select that model with llama.cpp ROCm 10.0 or Gufo. llama.cpp defaults to 262,144 tokens and the **Thinking (Effort: High)** profile. Gufo defaults to 1,048,576 tokens, **High** thinking effort, and **DSpark** when its sidecar is ready; choose **Disabled** for baseline decoding. Gufo's **Maximum output** defaults to `-1` (until EOS or the context is full). Both profiles use temperature 1 without sampling truncation. Context and output settings remain editable. In llama.cpp, choose **DSpark** under **Speculative decoding → Method** to enable it; **Disabled** keeps baseline decoding. DSpark uses three draft tokens by default, with editable draft count and GPU placement. An older same-named drafter is incompatible; use the pinned Models download.

## Qwen4 on Strix Halo

In llama.cpp **Models**, choose **Qwen4-35B-A3B** with UD-Q4_K_XL + Q8_0 Engram (46.48 GB combined) or the UD-Q8_K_XL stock pair (62.29 GB combined). The pinned download bundles include both required files. Q4 uses the **Engram table** selector; Q8 loads its original second shard automatically.

In **Server Mode**, select the matching Qwen4 profile under **llama-rocm-10.0**. Both profiles use high thinking effort, a 68,096-token context, F16 KV cache and batch/ubatch 2,048. **Speculative decoding → Method** defaults to **MTP** with two draft tokens; choose **Disabled** for baseline decoding. Context remains editable.

## Runtime requirements

### Standalone Loom on Strix Halo

Select **Loom** in Toolboxes, Models or Server Mode. The `rocm-10.0-loom` image uses the official Loom release and provides text inference for Inkling 2 Mini Q4 XL. Models downloads the revision-pinned Loom program package plus the matching Q4 target and Q8 DSpark drafter; complete local GGUFs are reused. The package is separate from the weights and requires both companions.

The Inkling profile defaults to one active request, native adaptive DSpark and elastic memory backing. **Speculative decoding → Method** offers **DSpark** and **Disabled**; **Draft tokens** can retain Auto or use an explicit count. Context defaults to 1,048,576 and remains editable without an upper clamp. Chat clients can set temperature and `reasoning_effort`; the model's native default is high reasoning, with a 64-candidate sampling cap. The chat API is `/v1/chat/completions` and the dashboard is `/dashboard/` on the selected port. This is the standalone Loom server; `hrx-staging` remains a separate llama.cpp toolbox.

On the tested Ryzen AI Max+ 395 with 128 GB RAM, both decoding modes served 1,048,026 input tokens plus 166 output tokens within the configured 1,048,576-token window.

Qwen4-35B-A3B uses its pinned author package, Q4_K_M backbone, Q5_0 Engram table, MTP weights and BF16 image encoder. **Image input** supports text and images. **Speculative decoding** defaults to **MTP** with two draft tokens; **Disabled** remains available. The current Qwen4 package uses Q8_0 MTP weights with two draft tokens, elastic backing, active GPU completion waiting and an 83 GB serving budget. Context defaults to 1,048,576 and remains editable; the native check exercised 1,046,574 input plus 256 output tokens. The separately labelled 128K/MTP3 package remains available.

AI Toolbox Cockpit supports either of these interactive-container combinations:

- Podman with Toolbx;
- Podman with Distrobox;
- Docker with Distrobox.

When both engines are installed, Distrobox can be pinned explicitly:

```bash
DBX_CONTAINER_MANAGER=docker ai-toolbox-cockpit
```

The server views launch native `podman run` or `docker run` commands. They mount host model/cache directories so data survives toolbox refreshes.

## What each view does

### Toolboxes

The Toolboxes view is the shared container control plane.

- Platform selection removes incompatible images from the list.
- Backend and channel filters keep a large catalog manageable.
- Row checkboxes are real selection state; moving the cursor does not select anything.
- Refresh inspects installed containers without starting them.
- Check Updates compares the registry tag timestamp with the local container creation time.
- Create / Update pulls selected images and recreates only confirmed update targets.
- Enter suspends the TUI while an interactive Toolbx/Distrobox shell is active.
- Delete always asks for confirmation.
- Model Manager opens ComfyUI's maintained in-toolbox `model_manager`.

The catalog covers AMD Strix Halo, Radeon AI PRO R9700, NVIDIA GB10, and Intel Arc B70. Server-only images are marked in the list: **Create / Update** pulls their image directly, **Enter** explains how to launch them in Server Mode, and **Delete** removes the cached image without deleting host model files. These images only require Podman or Docker; Toolbx/Distrobox is unnecessary.

### Server Mode

Every server endpoint has its own source file and pure command builder under `ai_toolbox_cockpit/backends/<backend>/`.

| Backend | Controls and defaults |
| --- | --- |
| llama.cpp | Local GGUF, image/engine, context, GPU layers, load mode, flash attention, KV-cache type, API key, GPU visibility, inference profiles, vision projector, MTP, and extra `llama-server` arguments |
| DS4 | Exact local GGUF, context, graph/distributed prefill, disk KV cache, SSD expert streaming, embedded MTP, external MTP or DSpark support model, compatible vision encoder, standalone/coordinator/worker roles, and tensor-parallel TCP/RoCE transport for DeepSeek V4.1 Flash Q2 |
| vLLM | Hugging Face repository or read-only local snapshot, tensor parallelism, concurrency, context, GPU utilisation, dtype, eager mode, API key, attention backend, and persistent HF/vLLM/Triton/AITER caches |
| ComfyUI | Model/input/output/user paths, host/port, BF16 VAE, GPU-only mode, mmap/smart-memory behavior, and cache mode |
| Gufo (Strix Halo only) | Revision-pinned Inkling 2 Mini Q4XL with DSpark, Qwen3.8 Flash Next Q4, Qwen3.8 Flash Next Uncensored Q4 Mix (text), Qwen3.8 27B Q4, and DeepSeek V4 Flash 0731 GGUF bundles. The standard Flash Next and 27B bundles offer optional BF16 vision projectors. MTP, DFlash2 or DSpark is selected by default when the matching sidecar is ready. Controls include context, concurrent requests, output limit, thinking effort (High by default), per-client queue limit, and localhost binding. |
| Maya (experimental; Strix Halo only) | Pinned GLM-5.3-Flash Maya-S24 and DeepSeek-V4.1-Flash-1017 Maya-S downloads, native preparation, Disabled, MTP or DSpark speculative decoding, context and localhost binding. See the [Maya guide](docs/MAYA.md). |
| Loom (Strix Halo only) | Pinned Inkling 2 Mini Q4 XL program package and weights, native chat API and dashboard, Disabled or adaptive DSpark, editable draft depth, context, memory backing and localhost binding. |
| Radiance (experimental; R9700 and Strix Halo) | Pinned native .rad downloads, GPU serving profiles, context, concurrent requests, thinking effort and Disabled or DFlash2 speculative decoding. Qwen4 uses native 1M context and High thinking by default. |
| Halogen Flash (Strix Halo only) | Qwen3.8-Flash-Next W4B quality/speed bundle, model directory, image/engine, host/port, native request context, KV pool positions, concurrency, and prompt cache |

The vLLM catalog imports the toolbox's model launch recipe rather than replacing it with generic defaults. Model-specific environment variables, parser flags, valid tensor-parallel sizes, eager mode, context, and locked attention implementations are applied by the command builder. DeepSeek V4, for example, keeps its model-specific sparse MLA path and does not receive a generic `--attention-backend` flag.

On R9700, install the rolling GGZ14, native-vLLM FP8 or current R9V channel from Toolboxes. Use Update to pull a newer image. In Models, download the exact curated artifact; the AMD 27B MXFP4 target additionally needs **Prepare MXFP4**, which writes a separate checkpoint and converter receipt. The DFlash2 FP8 draft is a separate downloadable artifact. See [GGZ14](https://github.com/kyuz0/amd-r9700-vllm-toolboxes/blob/main/GGZ14.md) for engine-specific setup.

**Server Mode → Inference engine** and **Models → Inference engine** list llama.cpp, GGZ14, Radiance, vLLM TheRock, tcclaviger and R9V directly on R9700. Each named engine shows its compatible curated weights and preparation controls. llama.cpp Models defaults to the tested Unsloth Qwen3.8 27B UD-Q4_K_XL and Flash Next UD-Q2_K_XL repositories; the GGUF picker marks and prioritizes the measured quantization, including complete shard sets. Choose **All curated repositories** for other models. The **Model Manager** button on a selected toolbox opens its matching Models view.

Toolboxes lists engine installations. GGZ14 has one entry: use **Server Mode → GPU build** to choose one card (RX9) or two cards (RX6). The matching rolling image and launch settings are selected together. Use **Download / Update build** for that channel; a missing image also downloads on first server launch. For llama.cpp, choose **ROCm 10.0** or **Vulkan RADV**, then use **Server Mode → Model / GPU profile** for the measured Qwen 27B single/dual-card, F16/Q8 KV, or Flash Next disk-PLE settings. These profiles share the installed engine image. Radiance has a toolbox for each supported architecture; its Flash Next serving profiles select native 262K or single-user 1M context and the matching cache allocation. Existing containers and model files are preserved when upgrading.

For **Qwen4-35B-A3B**, select **Radiance** on R9700 or a 128 GB Strix Halo, then download the **IQ8R-RTN** model in **Models** (54.2 GiB). R9700 offers one-, two- and four-GPU serving profiles. Strix Halo uses one concurrent request, BF16 KV and an 80 GiB allocation. Both platforms default to native 1,048,576-token context and High thinking. In **Speculative decoding**, choose **DFlash2** with seven draft tokens or **Disabled**; the drafter is included in the model file. Context remains editable above the default.

Server Mode offers everyday C1 and explicit measured server allocations. The benchmark's client concurrency is a separate setting. Use **Discover GPUs** in the selected engine image and enter the intended R9700 indices; enumeration can differ between ROCm and Vulkan. Flash Next keeps PLE on disk, and R9V's 64 GB profile disables the older large-context buttons. Rolling builds can change performance; recorded benchmark results identify the actual measured build.

For Flash Next on **two R9700s and a 64 GB host**, select **tcclaviger Flash Next · 2 R9700 cards · 64 GB RAM** in Toolboxes. Install pulls the publisher's rolling `docker.io/tcclaviger/vllm:latest` server image directly. In vLLM Models, download **Qwen3.8 Flash Next · tcclaviger MXFP4/FP8/GPTQ · dual R9700** (about 120 GB); this checkpoint needs no MXFP4 conversion. In vLLM Server, select that image and model, discover/select the two GPU indices, and set **NVMe PLE/cache directory** to persistent NVMe storage with about 42 GB free for PLE plus compiled caches. The first load creates the PLE file; later launches reuse it. This directory is separate from the compiled-cache reset controls.

The tcclaviger defaults reproduce the measured TP2/MTP-3 configuration: 36 GiB expert offload, disk PLE with a 4 GiB row cache, FP8 KV, 131072 maximum context, 16 server slots and a 56 GiB container limit with no container swap. The slot allocation is not a claim of C16 throughput: the measured single-user decode was 100.30 tok/s at zero history and 106.68 at 64K; short C2/C4 tests showed limited scaling. Minimum available host RAM was 2.40 GiB, so leave room for other applications. Host swap and kernel settings are unchanged. See the [tested configuration and results](https://local-llm-benchmarks.dev/tcclaviger.html). Only the dual-card text-serving profile is qualified; the image is a publisher distribution, not a Cockpit source build.

Toolbox-specific policy overrides keep hardware families separate. The GB10 vLLM image uses one GPU, vLLM's automatic CUDA attention selection, and no ROCm-only environment variables.

Purpose-built llama.cpp forks can declare a validated `recommended_use` profile in `toolboxes.json`. The server view uses it to explain the intended platform/model pairing, show operational notes, select an installed tested quant, apply fork-specific defaults, and warn before launch when the user deviates. The EngramHalo profile uses this mechanism for its SSD-backed engram, Q8 KV, and combined MTP/ngram recipe.

Server actions are enabled. Starting a server shows its generated command, suspends the TUI, runs the named container in the foreground, and removes that container after Ctrl+C.

## Model behavior

`models.json` has backend-specific sections:

- `llama_cpp.models`: curated GGUF repositories, inference profiles, MTP metadata, vision projector patterns, and compatibility;
- `ds4.models`: exact filenames, sizes, repositories, family metadata, and server defaults;
- `r9v.models`: revision-pinned IQ4_XS/FP8-MTP/Q8-vision package with SHA256 hashes and derived PLE metadata;
- `halogen.models`: revision-pinned HGN bundles with checkpoint, precision overlay or n-gram table, tokenizer files, optional vision, and expected file sizes;
- `gufo.models`: revision-pinned GGUF target bundles with exact file sizes, MTP/DFlash2/DSpark sidecars, and optional BF16 Qwen vision projectors;
- `loom.models`: revision-pinned program packages, Q4 target and DSpark drafter files, expected sizes and model-specific context defaults;
- `vllm.models`: Hugging Face repository IDs plus the launcher defaults imported from the vLLM toolbox;
- `comfyui.bundles`: workflow/model families, variant choices, and the toolbox downloader script used by `model_manager`.

The shipped catalog currently contains 35 llama.cpp repositories, 27 DS4 artifacts, five Gufo bundles, three Loom packages, one R9V package, six Halogen bundles, 19 vLLM repositories, and 26 ComfyUI bundles.

llama.cpp, DS4, and Gufo downloads are explicit, confirmed Hugging Face CLI operations. A llama.cpp model can also declare auxiliary downloads, such as a fork-specific MTP sidecar repository, without presenting the sidecar as a standalone main model. The curated R9700 vLLM artifacts have explicit download/repair actions in Models; other vLLM repositories can download from Hub when `vllm serve` resolves them. ComfyUI downloads are delegated to the image's workflow-aware manager because one workflow may require several checkpoints, encoders, VAEs, and LoRAs.

Cockpit prompts for Hugging Face authentication before each model transfer. Choose **Use Token** to use the configured token, enter a new token for this transfer, or select **Continue Anonymously** for public models. **Save new token in Cockpit** remembers a replacement. **Clear Saved Token** removes the token from Cockpit's configuration. Manage shell and Hugging Face CLI credentials separately.

### R9V on two R9700 GPUs

Tested configuration: **Qwen3.8 Flash Next, 2× R9700 32 GB, 64 GB host RAM and
NVMe**. The engine is offered only on the R9700 platform. It uses the ROCm 10
[R9V toolbox](https://github.com/kyuz0/amd-r9700-ai-toolboxes/blob/main/docs/r9v-rocm-10.0.md).

1. **Toolboxes:** select R9700, backend **R9V (R9700)**, then create/update the R9V toolbox. Its image is
   published through the source repository's manual build workflow.
2. **Models → R9V:** the tested package is preselected:
   `Dyluhn/Qwen3.8-Flash-Next-R9V-IQ4_XS`, revision
   `bf836f0c20b6c92fcad4226ad3115eb8a19f7582`. Download includes all 19 required
   files: three IQ4_XS shards, FP8 MTP, Q8 vision, tokenizer/configuration and
   expert placement. Download confirmation includes the model license; files
   are SHA256-verified afterward.
3. Set the package and PLE directories, then **Prepare PLE**. Allow 90.36 GiB for
   the package plus 26.82 GiB for extracted PLE. Existing files can be reused;
   **Verify SHA256** checks the package and any existing PLE. Scans check sizes.
4. **Server Mode → R9V:** select the image and package. Defaults are GPU indices
   `0,1`, TP2, MTP2, 67840 context, 1024-token prefill batches, one sequence,
   and `http://127.0.0.1:8004/v1` / model `qwen3.8-flash-next`. Set paths, GPU
   indices, API address/port/name and optional API key as needed. Advanced
   controls expose KV memory, dynamic expert-cache slots, logical expert offload,
   sequences and extra vLLM arguments. TP2, MTP2, SSD PLE and synchronous
   scheduling remain fixed.

The current rolling channel uses the qualified 64 GB host profile: 1,748,799,488 KV bytes per GPU and 16 dynamic expert-cache slots. Its older 128K/256K preset buttons are disabled. The retained legacy channel keeps those presets; see the toolbox documentation for their supported setup. PLE stays disk-backed.

Startup takes minutes. The model and PLE mounts are read-only; caches use a
separate directory. API keys are redacted from previews and not saved. Podman
is the tested runtime; Docker command generation is supported but GPU validation
is pending. More sequences or changed memory settings are outside the tested
64 GB profile. Temperature, output length and thinking are per-request settings.
Vision recognized test shapes but did not always return strict unfenced JSON.

### DeepSeek V4.1 Flash 1214 on a single 192 GB Strix Halo

In **Models → DwarfStar (ds4)**, search for **1214** and download both files
into the same models directory (about 374 GB total).

- [IQ2_XXS/Q2_K main model](https://huggingface.co/antirez/deepseek-v4.1-flash-gguf/blob/d87feb39c0e0011be15f59f6c0b528b6f796f313/DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf)
- [1214 MXFP4 DSpark drafter](https://huggingface.co/kyuz0/deepseek-v4.1-flash-gguf/blob/7f02dc007e11207c79cffd3d1be61b2277cacbe3/DeepSeek-V4.1-Flash-1214-DSpark-MXFP4.gguf)

In **Server Mode → DwarfStar (ds4)**, select the 1214 main model and
**Standalone**. The 262,144-token profile keeps experts in memory, enables
bounded replay and selects the matching drafter. Leave confidence on **Auto**
to let DwarfStar schedule drafts. If the drafter is missing, download it and
rescan the directory. SSD expert streaming is off.

This profile serves text. The ROCm 10.0 toolbox accepts the original V4.1
vision encoder revision, which has different weights from the 1214 encoder.

### DeepSeek V4.1 Flash Q2 on Strix Halo

Tested configuration: **DeepSeek V4.1 Flash Q2, AMD Strix Halo / gfx1151**. The
model is catalogued with the tested 262144 context, the matching
`DeepSeek-V4.1-Flash-Vision.gguf` encoder, and SSD expert streaming with a
`92GB` routed-expert cache. Select **Server Mode → DwarfStar (ds4)** and the Q2
model; the compatible vision encoder is offered automatically and the API
defaults to port `8000`.

The Models panel also offers the revision-pinned 7.42 GiB native-MXFP4
`DeepSeek-V4.1-Flash-DSpark-MXFP4.gguf` support model. Once downloaded, Server
Mode enables DSpark by default for V4.1 Q2, selects the matching sidecar and
leaves confidence on **Auto**, reproducing the qualified command. DwarfStar
currently resolves Auto to `0.7` on ROCm; this is its tested backend default,
not a universal threshold prescribed by DeepSeek. Enter a value from 0 to 1 to
override it.
The support model fixes the draft cap at five tokens and ds4 tunes its adaptive
scheduler automatically, so `--mtp-draft` does not control this DSpark path.

- **Standalone:** SSD streaming starts enabled with the `92GB` cache. Clear it to
  keep the experts fully resident when the host has enough RAM.
- **Coordinator/Worker:** selecting a distributed role reveals the tensor-parallel
  controls. `--tensor-parallel` is enabled, transport defaults to TCP, and
  choosing RoCE enables the RDMA device, port and GID-index fields. Cluster
  experts stay resident; SSD streaming is not applied in distributed mode. The
  Worker role runs the `ds4` CLI instead of the toolbox default `ds4-server`; it
  serves no HTTP API, so host and port are not passed and those fields are
  disabled while the worker is selected. The coordinator keeps `ds4-server`.
  DSpark remains available for the resident tensor-parallel path and passes its
  support model and confidence setting to both ranks. Bounded replay remains a
  separate opt-in setting.
- **InfiniBand:** every DwarfStar container gets the host's InfiniBand devices
  automatically when `/dev/infiniband` exists. Podman receives the device
  directory with the `rdma` group and an unlimited memlock ulimit; Docker
  receives each device node individually. Hosts without InfiniBand are unchanged
  and no flags are added.
- The coordinator link address defaults to port `9911`; both hosts need matching
  builds, model and vision files, and context settings.

## Halogen Flash on Strix Halo

[Halogen Flash](https://github.com/peonist-ai/halogen-flash-server) is a third-party closed-source project and container for Qwen3.8-Flash-Next on gfx1151. **Use at your own risk:** its implementation is harder to inspect and audit than the open-source backends.

Cockpit creates the Halogen server container with `--network=none`, giving it no direct Internet, LAN, or host-network access. It mounts only the selected checkpoint, overlay, tokenizer files, and optional vision weights read-only, plus the GPU devices required by the runtime profile. Turning on the on-disk prompt cache adds one read-write mount of that directory at `/cache`. It does not mount your home, the entire model directory, or engine sockets, and does not pass your Hugging Face token to the server. These restrictions reduce risk but do not remove it: the container still shares the host kernel and GPU driver, retains the profile's host IPC and unconfined seccomp settings, and can return anything it can read through API responses.

The API remains reachable through a Cockpit host listener, which forwards each incoming connection through `podman exec -i` or `docker exec -i` to the fixed API port on container loopback. No container ports are published and the relay provides no outbound route. It uses the image's `python3`, preserves streaming responses, and closes when serving stops. Host defaults to `127.0.0.1`; selecting a non-loopback address exposes the API on that interface without adding authentication. Run Cockpit on the GPU host; the relay binds where Cockpit runs.

Cockpit follows `ghcr.io/peonist-ai/halogen-flash-server:latest` and uses `--pull=always` with Podman and Docker to fetch the current image before each server launch. The host engine still needs registry access; a failed pull stops the launch. Model downloads also happen separately on the host. Model bundles remain revision-pinned; GPU operation and effective isolation remain experimental until validated on the remote GPU host.

1. Select **AMD Strix Halo**, select Halogen in **Toolboxes**, and use **Create / Update** to pull the image.
2. In **Models → Halogen Flash**, keep the default **v2** bundle or select **v2 + vision**. Downloads include `qwen38-flash-next-v2.hgn`, `qwen38-flash-next-ngram.hgn`, and the tokenizer from the [upstream weights repository](https://huggingface.co/peonist-ai/halogen-qwen3.8-flash-next), pinned to revision `3648cf1e6a3143e8946d52301570f26003c0bdb0`. The text bundle needs 109.8 GiB; vision adds 0.84 GiB. v2 requires Halogen server 0.15 or newer and carries its own precision, so it needs no W4B overlay. W4B quality/speed bundles remain available (about 118 GiB). Downloading v2 keeps existing W4B files; allow space for both if keeping them together.
3. The default folder is `~/halogen-models`. **Save Path** creates and saves a different folder; **Download / Repair** also uses the edited folder, creates it after confirmation, and resumes interrupted transfers. Disk availability and local bundle readiness are shown. An optional Hugging Face token uses Cockpit's existing token handling.
4. In **Server Mode → Halogen Flash**, select the matching bundle and start it. New selections default to v2; an existing saved bundle choice is preserved. Required file sizes are checked before launch, including the n-gram table or W4B overlay and tokenizer. For v2, Cockpit sets `HALOGEN_NGRAM_TABLE` and uses the checkpoint’s built-in MTP head by default. Individual bundle files are mounted read-only and the image's own entrypoint starts both engine and API. The host API relay defaults to `127.0.0.1:8731`.
5. Adjust native request context (up to 262144), KV pool positions, slots, prompt-cache mode, or the on-disk prompt cache as needed. Defaults follow release 0.5.4; extended YaRN context is not exposed. Ctrl+C stops the server and returns to Cockpit.

For faster generation with Halogen 0.20.7 or newer, select a **v2** bundle in **Models → Halogen Flash** and choose **Download faster MTP head (1.39 GiB)**. The same download works for v2 text and vision in that directory. In **Server Mode → Halogen Flash → Speculative decoding**, select **MTP** and set **MTP draft head** to **Faster**. Leave the draft-token fields blank for Halogen’s automatic settings, or enter 1–7 to override the greedy depth or the single-request sampled cap. The base checkpoint verifies drafts from either head.

For image input, download a **+ vision** bundle and select it in Server Mode. It adds the optional `qwen38-flash-next-vision.hgn` sidecar (0.84 GiB), reusing the checkpoint, n-gram table or W4B overlay, and tokenizer. Cockpit checks the sidecar before launch and sets `HALOGEN_VISION_TOWER` to its mounted path. Text bundles leave vision off. Both `/v1/chat/completions` and `/v1/responses` accept images as data URLs or base64; upstream refuses remote HTTP(S) image URLs. The server's default image limit is 2560×1440 pixels before downscaling. See the [upstream image flags](https://github.com/peonist-ai/halogen-flash-server/blob/main/docs/FLAGS.md#images).

**Prompt cache on disk** keeps the prompt cache in a directory instead of memory only, so a conversation that leaves RAM resumes from disk instead of re-prefilling, and it survives a server restart. Turn on **Enable disk cache** in **Server Mode → Halogen Flash** and set the **Cache directory**; a blank field uses the default `~/halogen-cache`. Cockpit creates it, mounts it read-write at `/cache`, and sets `HALOGEN_CACHE_DIR`. With the switch off the cache stays in memory only, as before, and the directory and its settings are disabled. The directory needs a filesystem that accepts direct I/O — tmpfs and overlay are refused by the engine, which keeps the cache in memory. Budget about 27 KiB per cached token. **Cache size limit (GiB)** bounds the directory, discarding least-recently-used conversations past it; blank uses the upstream 64 GiB default and `0` means no limit. Each engine build, checkpoint, context size and setting keeps its own subtree there, so **Other versions' caches** decides what happens to the ones left by older configurations: **Keep** leaves them so a rollback finds its cache warm, **Remove at startup** deletes them at launch and frees the space. The size limit bounds only the running configuration, never the older subtrees.

The `toolbox_compatible: false` field in `toolboxes.json` selects the shared server-only image lifecycle. It defaults to `true` for existing toolboxes. A server-only record must declare interactive support unavailable and server support available or experimental.

## Platforms and catalog scope

| Platform | Current catalog |
| --- | --- |
| AMD Strix Halo / gfx1151 | llama.cpp ROCm/Vulkan, vLLM TheRock, ComfyUI, DS4 variants, Gufo ROCm 10.0, Radiance ROCm 10.1, standalone Loom, and Halogen Flash |
| AMD Radeon AI PRO R9700 / gfx1201 | llama.cpp ROCm/Vulkan, Radiance ROCm 10.1, vLLM variants, R9V and experimental DS4 gfx1201 |
| Intel Arc B70 | llama.cpp SYCL and Vulkan |
| NVIDIA GB10 | [GB10 Toolboxes](https://github.com/kyuz0/gb10-toolboxes): llama.cpp CUDA 13, DS4 CUDA 13, and experimental vLLM CUDA 13 nightly |

Platform state is global and saved in `~/.config/ai-toolbox-cockpit/config.json`. Backend model directories and compiler-cache paths live in the same version-independent configuration.

## Architecture

```text
ai_toolbox_cockpit/
├── app.py                     # thin app shell, theme, platform state, update notice
├── assets/
│   ├── toolboxes.json         # platforms, full OCI refs, container names, capabilities
│   └── models.json            # backend-specific model/bundle schemas
├── catalog/                   # typed loading and cross-reference validation
├── runtime/                   # engines, Toolbx/Distrobox, registry, process lifecycle
├── views/                     # unified Toolboxes, Server Mode, and Models shells
└── backends/
    ├── llama_cpp/             # server and GGUF manager
    ├── ds4/                   # server and exact-artifact model manager
    ├── r9v/                   # R9700 server, pinned package and PLE preparation
    ├── halogen/               # Strix Halo server and HGN precision bundles
    ├── gufo/                  # Strix Halo server and pinned GGUF bundles
    ├── radiance/              # native .rad models and R9700/Strix Halo profiles
    ├── vllm/                  # server and HF defaults/cache browser
    └── comfyui/               # server and workflow-bundle/model-manager bridge
```

Important boundaries:

- JSON is data only; it cannot provide arbitrary shell templates.
- Runtime container names and display names are separate fields.
- `app.py` does not construct backend commands.
- Interactive operations suspend Textual before taking over the terminal.
- API keys are entered at launch time and are not persisted.

The complete schema rules and backend addition sequence are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). The one-backend-at-a-time hardware test procedure is in [`docs/REMOTE_VALIDATION.md`](docs/REMOTE_VALIDATION.md).

The complete schema and extension contract are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Milestones

### Milestone 1 — unified foundation: implemented

- Versioned catalogs and validation
- Platform/backend/channel navigation
- Podman/Docker and Toolbx/Distrobox discovery
- Full toolbox lifecycle and Docker Hub update checks
- Persistent settings and migration reads from the old cockpit files

### Milestone 2 — existing cockpit parity: implemented

- llama.cpp GGUF manager, server mode, vision, profiles, and MTP
- DS4 exact model manager, standalone/distributed server mode, disk KV cache, SSD streaming, and model defaults

### Milestone 3 — additional backends: implemented, hardware validation ongoing

- vLLM defaults-aware HF/cache browser and direct server launcher
- ComfyUI workflow catalog, existing model-manager bridge, and direct server launcher

The code and generated commands are covered locally. The GB10 llama.cpp, DS4, and vLLM paths have been exercised with real models; additional platform/backend combinations still need one-at-a-time validation on their intended hardware. See `IMPLEMENTATION_NOTES.md`.
The executable checklist is in [`docs/REMOTE_VALIDATION.md`](docs/REMOTE_VALIDATION.md).

### Milestone 4 — platform expansion: ongoing

- Extend the GB10 catalog beyond its llama.cpp, DS4, and vLLM toolboxes
- Add future backend packages without changing the app shell

## Safe local validation

The local suite does not pull images, create containers, download models, or run a GPU workload:

```bash
python -m pytest -q
python -m compileall -q ai_toolbox_cockpit
python -m pip wheel --no-deps --no-build-isolation . --wheel-dir dist
```

Command tests cover toolbox operations and representative llama.cpp, DS4, Gufo, vLLM, and ComfyUI launch construction. The Textual smoke test mocks container inspection and the update network call.


### Gufo NPU host setup

Cockpit's NPU speech profiles request an 8 GiB locked-memory (`memlock`) limit.
For rootless Podman, the login running Cockpit must allow at least that amount.
[Gufo's host setup](https://github.com/gufo-org/gufo/blob/main/docs/install.md#memory-settings)
recommends unlimited locked memory. Configure it for your account on the machine
running Cockpit:

```sh
printf '%s - memlock unlimited\n' "$(id -un)" | sudo tee /etc/security/limits.d/90-gufo-memlock.conf
```

This user-specific setting survives reboots and applies to new PAM login sessions,
such as a fresh SSH login. Disconnect and reconnect, then check `ulimit -Hl` before
starting Cockpit: it should report `unlimited` or at least `8388608` KiB. Existing
Cockpit processes, shells and tmux sessions retain their previous limits. For a
systemd system service, set `LimitMEMLOCK=infinity` on that service. A systemd
user service also needs its user manager to permit the higher hard limit; see
[systemd resource limits](https://www.freedesktop.org/software/systemd/man/latest/systemd.exec.html#LimitCPU=).
Increasing the limit does not reserve that amount of RAM.

### Gufo NPU speech

In **Models → Gufo**, download **Qwen3-TTS 1.7B VoiceDesign — NPU speech**. In **Server Mode → Gufo**, select that profile and start the server. The profile uses the normal Gufo toolbox, exposes the NPU device, and defaults to port 18081. The host must provide a working amdxdna driver and /dev/accel/accel0 with read/write access for your account. VoiceDesign’s fused NPU talker covers 4,096 positions; larger contexts use Gufo’s CPU/NPU path.

Send speech requests to the selected port:

```sh
curl http://127.0.0.1:18081/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts-12hz-1.7b-voice-design","input":"Hello from Gufo.","instructions":"A calm, clear English voice.","response_format":"wav"}' \
  --output speech.wav
```

VoiceDesign runs as a separate Gufo service from a text model. A client sends the generated text to the speech endpoint. Upstream warns that simultaneous heavy GPU and NPU work can hang some Strix Halo hosts; run their requests sequentially. See [Gufo host setup](https://github.com/gufo-org/gufo/blob/main/docs/install.md).

### Gufo speech to text

In **Models → Gufo**, download **Qwen3-ASR 1.7B — Speech to text**. In **Server Mode → Gufo**, select that profile and choose **GPU** or **NPU** under **Compute device**. The profile defaults to NPU with 1,024 tokens per audio chunk. Both devices use the normal Gufo toolbox and the same revision-pinned BF16 model. NPU requires a working amdxdna driver and read/write access to `/dev/accel/accel0`. The default port is 18082.

Upload a recording to transcribe it:

```bash
curl http://127.0.0.1:18082/v1/audio/transcriptions \
  -F file=@speech.wav -F model=qwen3-asr-1.7b -F response_format=json
```

WAV, FLAC, MP3, Ogg and WebM are supported; M4A/AAC is unsupported. Recordings can be up to 30 minutes, subject to the server upload-size limit (8 MiB by default; adjust with `--max-request-bytes` in Extra Gufo args). Gufo splits long recordings into audio chunks. **Context per audio chunk** controls each chunk's capacity. Add `-F stream=true` for transcript events, or use `/v1/realtime?intent=transcription` for live PCM audio. Decoding is greedy; request temperature must be 0.
