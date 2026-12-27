# Qwen3.8 on Intel Arc Pro B70

Select **Intel Arc B70** as the platform. These profiles target 32 GB Arc Pro B70 cards on Linux with a working Intel GPU driver and Podman/Toolbx or Docker/Distrobox. The engine libraries are packaged in the images; no host oneAPI installation is needed.

## Install and choose an engine

Upgrade Cockpit with `pipx upgrade ai-toolbox-cockpit`, then open **Toolboxes** and use **Create / Update** for the engines you want. Source recipes and build workflows are maintained in [intel-b70-ai-toolboxes](https://github.com/kyuz0/intel-b70-ai-toolboxes).

| Engine in Cockpit | Model / quantization | B70 cards | Context allocation | Decoding |
| --- | --- | --- | --- | --- |
| B70 upstream vLLM | RedHatAI Qwen3.8 27B INT4 | 1 or 2 | 67,840 | Baseline or embedded MTP3; graphs |
| B70 upstream vLLM | Official Qwen3.8 27B FP8 | 2 | 67,840 | Baseline or embedded MTP3; eager |
| b70-llama-vulkan | Unsloth Qwen3.8 27B UD-Q4_K_XL | 1 | 67,840 | Baseline or embedded MTP3; F16 KV |
| b70-llama-sycl | Unsloth Qwen3.8 27B UD-Q4_K_XL | 1 | 67,840 | Baseline or embedded MTP3; F16 KV; optimized weight path disabled |
| B70 Intel LLM Scaler | RedHatAI Qwen3.8 27B INT4 | 1 | 67,840 | Baseline, eager |
| B70 Trellis | turboderp Qwen3.8 27B EXL3 4.00 bpw | 1 | 67,840 | Embedded MTP3; FP8 KV; prefix caching off |
| B70 Optimization Lab FP8 | Official Qwen3.8 27B FP8 | 1 | 32,768 | MTP5 with draft-only INT4 shortlist; CPU embeddings; prefix caching off |
| llama.cpp SYCL Flash Next (patched) | AtomicChat Flash Next AD4.27 | 2 | 68,096 | Baseline or separate Q4 MTP3; Q8 K / Q4 V cache |
| Strata B70 | AtomicChat Flash Next AD4.27 native pack | 2 | 68,096 | Baseline or separate official MTP converted to Q2 |

All presets use one active sequence. Context allocation includes the prompt and generated answer; 67,840 positions leave room beyond a 65,536-token conversation history. The single-card Optimization Lab profile has a smaller context limit and allocates 97.5% of GPU memory. Close other GPU workloads before starting it.

Trellis, Optimization Lab, Strata and the patched Flash Next engine are explicitly experimental. Trellis and Optimization Lab reprocess conversation history because their profiles disable prefix caching. Their speed should not be interpreted as a working-cache replacement for the upstream profile. Optimization Lab packages a pinned publisher binary and its matching Python overlays.

## Qwen3.8 27B

1. In **Models**, select the named engine and download its curated checkpoint. Upstream and Scaler share the RedHatAI INT4 download; upstream and Optimization Lab share the official FP8 download. Revisions and required files are pinned in the catalogue.
2. For llama.cpp, choose **Tested B70 models**, then the Unsloth 27B **UD-Q4_K_XL** quant. This GGUF already contains the MTP head.
3. In **Server Mode**, select the same engine and model. Use **Discover GPUs** and choose the B70 indices reported by that engine. Vulkan and SYCL indices can differ; do not assume the sample device number is correct on another computer.
4. For upstream vLLM, choose tensor parallel size **1** or **2** for INT4, or **2** for official FP8, and select the matching number of Intel device indices. Choose **MTP** for the speculative configuration shown in the episode. Scaler exposes the baseline configuration.
5. Start the server. Cockpit shows the generated command before launch. The endpoint binds to localhost by default; Ctrl+C stops the server and returns to Cockpit.

The episode’s two-card llama.cpp baseline controls use the same 27B GGUF and F16 KV cache. Disable MTP, select both B70 device indices, and add `--split-mode layer --tensor-split 1,1` in **Extra args**. Keep the other 27B defaults. Two-card MTP is not part of those controls.

For the upstream INT4 throughput configurations, select TP **2**, disable MTP, and set **Concurrent requests** to **8** or **16**. The normal interactive preset remains one sequence.

## Flash Next with patched llama.cpp

Install **llama.cpp SYCL Flash Next (patched)**. In **Models → llama.cpp → Tested B70 models**, download the AtomicChat **AD-4.27bpw-Q4_K_M-M64** quant and the separate **Qwen3.8-Flash-Next-MTP-Q4_K_M.gguf** sidecar. The main model has 33 shards, totalling about 94.5 GB; the sidecar is about 2.6 GB.

In Server Mode, select the AtomicChat model and patched engine. The profile uses both B70s with layer splitting and places the draft on the second SYCL device. Select the Q4 MTP sidecar for MTP3, or uncheck MTP for the baseline. This profile is distinct from the standard 27B SYCL image.

## Flash Next with Strata

Install **Strata B70**. In **Models → Strata**, choose a models directory, select **Download / Repair**, then **Prepare for Strata**. Preparation builds the native pack, downloads the pinned official MTP tensors (about 5.2 GB), and creates the Q2 draft runtime. The original GGUF shards remain in place. Allow additional disk space for the generated files; the dual-card Flash Next configuration was tested with 64 GB of host RAM.

When the status says **Ready for Strata**, open **Server Mode → Strata** and select baseline or MTP. Strata uses both B70 cards. Its native pack and draft runtime are separate from llama.cpp's Q4 draft file.

To use both Flash Next engines without downloading the main shards twice, download them through Strata with its models directory set to the same parent directory used by llama.cpp (normally `~/models`). Then use **Scan Local** in llama.cpp and select those existing AtomicChat shards; download only the separate Q4 MTP sidecar there.

## Sources

Trellis replaces the archived EXL3-XPU entry. Install B70 Trellis from Toolboxes, then select Trellis in Models and Server Mode; the existing EXL3 model directory is reused. The profile keeps prefix caching disabled, so follow-up requests reprocess conversation history. Existing EXL3-XPU containers are not automatically deleted.

The release combines [upstream vLLM](https://github.com/vllm-project/vllm), [llama.cpp](https://github.com/ggml-org/llama.cpp), [Trellis](https://github.com/sybil-solutions/trellis-serve), and the [B70 Optimization Lab](https://github.com/steveseguin/b70-optimization-lab) with the pinned build recipes in the [B70 toolbox repository](https://github.com/kyuz0/intel-b70-ai-toolboxes/tree/main/toolboxes). Each recipe records source or publisher-image provenance. The model selector supplies the compatible quantization and sidecars for each engine.

## Qwen3 speech with llama.cpp SYCL

In **Models**, choose **llama.cpp** and **Tested B70 models**. Each Qwen3 speech download includes its required Q8_0 audio projector. In **Server Mode**, select **b70-llama-sycl**, choose the downloaded model and pick the matching **Server allocation**. The two-card options appear for the files below. The context values are shared server allocations and can be edited.

| Model | Server allocation | Concurrent requests | Total context | Local API |
|---|---|---:|---:|---|
| Qwen3-ASR 1.7B Q8_0 | Two B70s · GPU audio encoder | 2 | 8192 | `qwen3-asr` on port 8091, `/v1/audio/transcriptions` |
| Qwen3-TTS 1.7B Base Q4_K_M | Two B70s · CPU audio decoder | 1 | 2048 | `qwen3-tts` on port 8092, `/v1/audio/speech` |

Start each service in a separate terminal. ASR uses the first GPU for the audio encoder and the second for the model. TTS splits the model across both cards in a 45/55 ratio and runs its projector on the CPU. You can edit device placement in **Extra args**. If several matching projectors exist, select the desired file.

For speech synthesis, send plain text and a language code such as `it` or `en`. If you also run Nano, start both speech services and process a sample before launching Nano so its automatic prompt batch accounts for their memory use.

```bash
curl -fsS http://127.0.0.1:8092/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts","lang":"it","input":"Buongiorno, come stai?"}' -o sample.wav
curl -fsS http://127.0.0.1:8091/v1/audio/transcriptions -F model=qwen3-asr -F file=@sample.wav
```

## XeStrata image generation and editing

1. On Intel B70, select **XeStrata** in **Toolboxes** and install **XeStrata B70**.
2. In **Models**, choose **Qwen-Image-2.1-Turbo · Q8_0** and **Download / Repair**. The four files total 16.94 GiB. Keep the image model, text encoder, vision projector and VAE under the same models directory. The default is `~/models/xestrata`.
3. In **Server Mode**, select **XeStrata**, choose the GPU index and press **Start XeStrata**. The default is GPU 0 and loopback port 8093. The server stays online while the GPU worker exits between requests. Each request includes worker startup time.

Generate an image with a JSON request or edit images using multipart file fields. The response includes a base64-encoded PNG in `data[0].b64_json`.

```bash
curl -fsS http://127.0.0.1:8093/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen-image-2.1-turbo","prompt":"A fox in a snowy forest","size":"1024x1024"}' > generation.json

curl -fsS http://127.0.0.1:8093/v1/images/edits \
  -F 'model=qwen-image-2.1-turbo' -F 'size=1024x1024' \
  -F 'image[]=@fox.png' -F 'image[]=@scarf.png' \
  -F 'prompt=Put the scarf from image 2 on the fox in image 1.' > edit.json
```

Reference images use additional GPU memory even with layer streaming. If a request cannot fit, use a GPU with more available memory or reduce the reference count.
