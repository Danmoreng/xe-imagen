# XE Imagen · Linux quick start

The alpha archives target Ubuntu 24.04 on x86-64. The tested GPU is the Intel Arc Pro B70. Install a recent Intel GPU driver with Battlemage support and give your user access to the render device. The application does not install or replace GPU drivers.

## 1. Check the package

Download the archive and its matching checksum from [Releases](https://github.com/Danmoreng/xe-imagen/releases). Choose **core** for the generator, editor, queue and shared gallery. **search** adds the optional EmbeddingGemma backend. Use one archive at a time in a fresh directory.

```sh
sudo apt-get update
sudo apt-get install libze1 libpng16-16t64 libjpeg-turbo8 libicu74 libsqlite3-0 libssl3t64 libstdc++6 git
# For the search build, also install libvulkan1 and an Intel Vulkan driver.
sha256sum -c *.tar.gz.sha256
tar -xzf xe-imagen-*.tar.gz
cd xe-imagen-*/
./xe-imagen --version
./xe-imagen options
```

The Level Zero loader (`libze1`) also needs a working Intel device driver. If the machine already uses another Intel stack, check `ldd ./xe-imagen` before changing system packages. The installed binary contains Studio, the HTTP server and the GPU kernels. It runs without a Node.js server or a Python environment.

With the current source build, run `./xe-imagen devices` before downloading weights. Older archives may lack this command. **Verified** identifies hardware tested on real silicon. **Experimental** identifies a compatible device that still needs hardware validation. **Unsupported** means the device fails a runtime requirement. Check the memory plan for each model and profile even on verified hardware. See the [B70 validation report](VALIDATION.md).

## 2. Supply the model files

Review [Ideogram's 4.6 agreement](https://ideogram.ai/legal/ideogram-4-6-non-commercial-model-agreement/) before downloading. The engine's Apache license covers the project code. Each model and its assets have their own terms. Obtain authorized copies from the [pinned Ideogram repository](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/tree/d93b2476272e07ca999f8931ed950b7d8691c2ac). The required files total about 19.3 GB on disk.

Use a separate model directory outside all Git checkouts. Place the files under it with the following relative paths. Follow the links to the model provider, including any access or license steps.

| File | Role |
| --- | --- |
| [diffusion_models/ideogram_4.6_int8_convrot.safetensors](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/blob/d93b2476272e07ca999f8931ed950b7d8691c2ac/diffusion_models/ideogram_4.6_int8_convrot.safetensors) | Image transformer |
| [text_encoders/qwen3vl_8b_int8_convrot.safetensors](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/blob/d93b2476272e07ca999f8931ed950b7d8691c2ac/text_encoders/qwen3vl_8b_int8_convrot.safetensors) | Text and vision encoder |
| [vae/flux2-vae.safetensors](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/blob/d93b2476272e07ca999f8931ed950b7d8691c2ac/vae/flux2-vae.safetensors) | Autoencoder |
| [loras/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/blob/d93b2476272e07ca999f8931ed950b7d8691c2ac/loras/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors) | Optional prompt enhancement |
| [EmbeddingGemma 2 BF16 GGUF pair](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/tree/58faf90940886df2d62be555c8765d00dac362c5) | Optional visual search in the search build |

## 3. Prepare the tokenizer and inspect memory

The native preparation command reads tokenizer files, model constants and prompt templates from a pinned ComfyUI checkout. Only a source checkout is needed. It does not execute ComfyUI. Keep these assets outside the repository. If you compiled the project from source, run these commands from the project root and set `XE=./build/xe-imagen`.

```sh
XE=./xe-imagen
ROOT="$HOME/.local/share/xe-imagen"
M="$ROOT/models/ideogram46-int8.json"
C="$ROOT/ComfyUI"
mkdir -p "$ROOT/models" "$ROOT/outputs"
test -e "$M" || cp tools/imagegen/ideogram46-int8.json "$M"
# Place the model files in "$ROOT/models" as shown above.
git init -q "$C"
git -C "$C" fetch --no-tags --depth=1 https://github.com/Comfy-Org/ComfyUI.git 35415aed11de69d5aee991790e29648e3dabfacd
git -C "$C" checkout -q --detach FETCH_HEAD
"$XE" prepare "$M" "$C"
"$XE" plan "$M"
"$XE" inspect "$M" --prompt 'A blue ceramic teapot in a sunny kitchen' --seed 114
```

Use a new directory for the reference checkout. The manifest contains the expected component sizes and SHA-256 digests. Supply regular files inside the model directory. Links pointing outside the directory fail validation. Memory depends on prompt length, resolution, references and live allocations. The planner uses the profile in the manifest. Check available VRAM separately.

### Optional Anima Turbo

See the [Anima guide](ANIMA.md) for the three model files, separate license, tokenizer update and reproducible ComfyUI workflow. This experimental backend supports text to image.

### Optional FLUX.3 Image Klein

Review the [FLUX Kommunity License](https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/main/LICENSE.md) and obtain the [Comfy checkpoints](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy). Add `diffusion_models/flux3-image-klein-int8-convrot.safetensors` and `text_encoders/qwen3vl_4b_int8_convrot.safetensors` next to the corresponding Ideogram weights. The VAE and prepared tokenizer are shared. Use a build that includes the FLUX manifest.

```sh
cp tools/imagegen/flux3-int8.json "$ROOT/models/"
"$XE" verify "$ROOT/models/flux3-int8.json"
```

Keep the Ideogram manifest as the Studio entry point. Select **Generate → Parameters → Model → FLUX.3 Image Klein** for [generation, editing and layout control](FLUX3.md).

## 4. Start Studio

```sh
"$XE" serve --manifest "$M" --output "$ROOT/outputs" --port 8147
```

Open [Studio](http://127.0.0.1:8147/), choose Speed, enter a prompt and press **Generate**. The first request loads the weights. Use **GPU → Sleep** to free the device. All clients share the same gallery and controls. Keep the unauthenticated listener private.

Add options to the same command as needed.

- `--preload speed` loads Speed before the first job.
- `--magic-lora "$ROOT/models/loras/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors"` enables Enhance.
- `--gallery-models "$ROOT/models/search" --gallery-device b70` uses the search build. Put `embeddinggemma-2-BF16.gguf` and `mmproj-embeddinggemma-2-BF16.gguf` in that directory. Image indexing can use B70 Vulkan between Speed jobs. CPU indexing is the fallback. Search queries run on CPU.
- `--verified-cache "$HOME/.cache/xe-imagen/verified"` reuses successful checks on unchanged files. Use a private, trusted local filesystem.

See the [XE Imagen guide](https://github.com/Danmoreng/xe-imagen/blob/main/docs/GUIDE.md) for recipes, structured layouts, advanced options and the HTTP API.
