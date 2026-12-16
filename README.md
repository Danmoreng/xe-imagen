# XE Imagen

Generate and edit images locally on an **Intel Arc Pro B70** running Linux. One executable includes the native C++20 inference engine, **XE Imagen Studio** for your browser, an HTTP API and a command-line renderer.

[Quick start](docs/QUICKSTART.md) · [Download](https://github.com/Danmoreng/xe-imagen/releases) · [Studio guide](docs/GUIDE.md#using-the-workspace) · [HTTP API](docs/GUIDE.md#http-example) · [Architecture](docs/ARCHITECTURE.md)

![Studio showing a FLUX.3 watercolor of Venice beside its prompt and generation settings](docs/assets/studio.jpg)

## Engine and models

The engine runs OpenCL kernels through Intel Level Zero and uses XMX for matrix operations. Choose **Quality** or **Speed** for each render. The server processes one GPU job at a time and keeps the selected model in memory between jobs. Use **GPU → Sleep** to free the device while keeping Studio and the gallery available.

| Model | Prompt and editing tools | References | Max square |
| --- | --- | --- | --- |
| [Ideogram 4.6 Dev](docs/QUICKSTART.md#2-supply-the-model-files) | Text, palettes, positioned objects and lettering | Up to 16 | 4096 × 4096 |
| [FLUX.3 Image Klein](docs/QUICKSTART.md#optional-flux3-image-klein) | Text, reference-guided edits and layouts expressed as captions | Up to 10 | 4096 × 4096 |
| [Anima Turbo 1.2b](docs/ANIMA.md#install) | Text to image with optional prompt weights | None | 1920 × 1920 |

## Studio

In **Generate**, choose a model at the top right. Studio shows the tools it supports and remembers its sampling settings. Type **@** to insert a reference image directly into the prompt. With **Enhance** enabled, you can review the suggested description or apply a structured layout.

| Layout editor | Gallery |
| :---: | :---: |
| [![A selected radio with its settings next to the bounding box](docs/assets/layout.jpg)](docs/assets/layout.jpg) | [![Gallery with one search field, filters and star ratings](docs/assets/gallery.jpg)](docs/assets/gallery.jpg) |
| Select an object in the list or on the canvas to edit it in place. Prompt and layout edits have separate undo histories. | Search prompts and tags, rate images and reopen a render with its settings. Optional visual search finds images by content in the same field. |

## Get started

1. Download the [Linux x86-64 release](https://github.com/Danmoreng/xe-imagen/releases). Choose **core** for Studio and generation or **search** to add EmbeddingGemma visual search.
2. Follow the [quick start](docs/QUICKSTART.md) to check the Intel GPU runtime, supply the model files and prepare the tokenizer. The B70 is verified. Other Battlemage G21 and G31 cards are experimental.
3. [Start the server](docs/QUICKSTART.md#4-start-studio) and open [Studio](http://127.0.0.1:8147/). Keep the server private. It has no authentication.

## Build from source

See the [build guide](docs/GUIDE.md#build-from-source) for Ubuntu and Arch Linux, the [CLI and tests](docs/GUIDE.md#native-cli-and-tests) for local rendering and the [architecture overview](docs/ARCHITECTURE.md) for engine internals.

## License

[Apache 2.0](LICENSE) · [Third-party notices](NOTICE). Model weights and tokenizer assets are distributed separately. Review the terms for [Ideogram](https://ideogram.ai/legal/ideogram-4-6-non-commercial-model-agreement/), [FLUX.3](https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/main/LICENSE.md) and [Anima](https://huggingface.co/circlestone-labs/Anima/blob/1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101/LICENSE.md).
