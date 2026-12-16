# Seven scenes on the Intel Arc Pro B70

On 14 December 2026 we rendered seven plain prompts with Ideogram 4.6 Dev and FLUX.3 Image Klein. Each scene uses the same dimensions, seed and initial noise across both models. Each XE Imagen result has a ComfyUI reference made with the same model, prompt tokens, schedule and initial noise. The models use different text encoders and sampling defaults.

[15 December Speed kernel update](STAGED-QK.md) · [Image pairs](#image-pairs) · [Workload](showcase.json) · [Measurements and hashes](showcase-b70.json) · [Earlier warm runs](README.md)

![Mean elapsed seconds, time saved and SSIM](../docs/assets/showcase-time.svg)

## Per-image results

Times are seconds through PNG output, including model loading. RGB SSIM compares the decoded 8-bit PNG with the reference before conversion to WebP. A small shift in fine detail can lower the score even when the subject and composition look similar. The 0.95 marker is a comparison target. It does not measure prompt adherence.

### Ideogram 4.6 Dev

12 Euler steps with Ideogram4 (mu 1.25, std 2.25, alpha 0.25), adaptive cache off.

| Scene | ComfyUI | Quality | Speed | Quality SSIM | Speed SSIM |
| --- | ---: | ---: | ---: | ---: | ---: |
| [canal](#canal) | 51.16 | 36.68 | 26.58 | 0.8851 | 0.8598 |
| [radio](#radio) | 51.40 | 36.39 | 26.18 | 0.9942 | 0.9857 |
| [cliffs](#cliffs) | 51.11 | 36.58 | 26.55 | 0.9912 | 0.9829 |
| [terraces](#terraces) | 51.13 | 36.64 | 26.65 | 0.9488 | 0.9331 |
| [forest](#forest) | 51.10 | 36.68 | 26.56 | 0.9880 | 0.9847 |
| [ferry](#ferry) | 51.26 | 36.72 | 26.66 | 0.9694 | 0.9655 |
| [summit](#summit) | 51.08 | 36.65 | 26.51 | 0.9670 | 0.7937 |
| **Mean** | 51.18 | 36.62 | 26.53 | 0.9634 | 0.9293 |

### FLUX.3 Image Klein

16 Euler steps with Simple, no references or edit caching.

| Scene | ComfyUI | Quality | Speed | Quality SSIM | Speed SSIM |
| --- | ---: | ---: | ---: | ---: | ---: |
| [canal](#canal) | 35.87 | 25.29 | 18.69 | 0.9938 | 0.9864 |
| [radio](#radio) | 35.88 | 25.15 | 18.53 | 0.9897 | 0.9744 |
| [cliffs](#cliffs) | 35.82 | 25.24 | 18.70 | 0.9940 | 0.9916 |
| [terraces](#terraces) | 35.77 | 25.26 | 18.68 | 0.9926 | 0.9830 |
| [forest](#forest) | 35.80 | 25.38 | 18.74 | 0.9954 | 0.9934 |
| [ferry](#ferry) | 35.76 | 25.28 | 18.70 | 0.9944 | 0.9810 |
| [summit](#summit) | 35.81 | 25.27 | 18.70 | 0.9954 | 0.9946 |
| **Mean** | 35.82 | 25.27 | 18.68 | 0.9936 | 0.9864 |

![SSIM for each scene and profile](../docs/assets/showcase-ssim.svg)

## A closer look at the climbing rope

The mountaineer prompt puts a coil of rope on one shoulder and leaves the side open. In Ideogram, the rope moves from the viewer’s left in the reference and Quality to the right in Speed. Both positions follow the prompt. The change lowers SSIM because it moves a large patch of bright pixels across the image.

| Ideogram · ComfyUI | Ideogram · Quality | Ideogram · Speed |
| :---: | :---: | :---: |
| ![Reference portrait, rope on the left](../docs/assets/summit-ideogram-comfy.webp) | ![Quality portrait, rope on the left](../docs/assets/summit-ideogram.webp) | ![Speed portrait, rope on the right](../docs/assets/summit-ideogram-speed.webp) |

| FLUX.3 · ComfyUI | FLUX.3 · Quality | FLUX.3 · Speed |
| :---: | :---: | :---: |
| ![FLUX.3 reference mountaineer](../docs/assets/summit-flux3-comfy.webp) | ![FLUX.3 Quality mountaineer](../docs/assets/summit-flux3.webp) | ![FLUX.3 Speed mountaineer](../docs/assets/summit-flux3-speed.webp) |

## Prompts

All examples are text-to-image at CFG 1, denoise 1 and batch size 1, without prompt enhancement or a negative prompt. The left link opens Ideogram and the right link opens FLUX.3. Both preview files are full-size WebP copies of the Quality renders.

### Canal

1920 × 1280 · Seed 25167 · [Ideogram](../docs/assets/canal-ideogram.webp) · [FLUX.3](../docs/assets/canal-flux3.webp)

> A wide plein-air watercolor on warm white cold-pressed cotton paper, looking down a quiet narrow Venetian canal after a summer shower. From a high viewpoint, a dark green wooden boat tied to two striped poles occupies the lower right. Salmon and burnt sienna facades with faded teal shutters rise on the left. A single ochre footbridge spans the middle distance, with two tiny figures sharing a vermilion umbrella. A few nearly white sheets hang from a line in the upper left. Luminous pale sky. The canal dissolves the buildings into broken vertical ribbons of cobalt, rose and olive, interrupted by bare white paper glints. Transparent layered washes, cauliflower blooms in the clouds, granular pigment pooling along edges and economical dry-brush accents over faint graphite construction lines. The painting fills the sheet with an irregular white edge. No frame or signature.

### Radio

1920 × 1280 · Seed 140703 · [Ideogram](../docs/assets/radio-ideogram.webp) · [FLUX.3](../docs/assets/radio-flux3.webp)

> A meticulously art-directed 3D product rendering of a single compact retro-futuristic portable radio on a powder blue seamless studio sweep. The radio is a low rounded rectangular block of persimmon orange matte enamel. The left two-thirds of the face is filled by a large circular perforated speaker grille with perfectly concentric rings of tiny holes. On the right a curved smoked-glass frequency display glows warm amber and reads exactly “FM 87.5” in cream monospaced digits. Beneath the display are two silver knurled aluminum knobs. A short telescopic chrome antenna tilts to the right, and a braided cream wrist strap coils loosely on the tabletop. A small teal ceramic sphere sits to the left of the radio. Three-quarter view from slightly above, product centered with generous breathing room. Physically based materials, fine enamel microtexture, broad softbox highlights, delicate natural contact shadows, subtle reflections, clean industrial design, no logos.

### Cliffs

1920 × 1280 · Seed 702988 · [Ideogram](../docs/assets/cliffs-ideogram.webp) · [FLUX.3](../docs/assets/cliffs-flux3.webp)

> An atmospheric landscape photograph from a windswept hillside on the Faroe Islands, looking down across a steep grass-covered headland to a waterfall that drops directly into the North Atlantic on the right. Silver spray blows sideways in a gust of wind. One tiny white house with a red gable roof catches a shaft of late afternoon light on a vivid green shelf above the falls. Layered basalt cliffs recede to the left into sea fog. A narrow muddy path snakes down from the foreground through copper-tipped grasses. The ocean below is a dark jade green with a few bright streaks of breaking surf. A lowering charcoal storm cloud hangs above a narrow sliver of lemon light. Subtle film grain, documentary travel photography, vivid but believable color and strong diagonal composition.

### Terraces

1920 × 1280 · Seed 410593 · [Ideogram](../docs/assets/terraces-ideogram.webp) · [FLUX.3](../docs/assets/terraces-flux3.webp)

> A sweeping wide landscape photograph of terraced rice fields in northern Vietnam in the early monsoon season. Water-filled terraces curl in organic contour lines across a steep mountainside, alternating silver reflections of the sky with thin vivid green rims. In the lower left two tiny farmers wearing conical straw hats walk along a narrow raised path, one carrying two baskets on a shoulder pole. A small weathered timber shelter with a rust-red roof anchors the middle right. Behind it, layer after layer of blue-green karst peaks fades into low, luminous mist. A narrow shaft of late afternoon sunlight breaks through heavy slate clouds and picks out one S-shaped ribbon of water. Elevated viewpoint from the opposite slope, long lens compression, fine detail in the closest grass and distant atmospheric perspective. Quiet, believable travel photography with rich natural greens, no text.

### Forest

1920 × 1280 · Seed 215302 · [Ideogram](../docs/assets/forest-ideogram.webp) · [FLUX.3](../docs/assets/forest-flux3.webp)

> A wide oil landscape on rough canvas of a lone red fox crossing a narrow footbridge over a fern-filled ravine in a dense spruce forest. Viewed from below, immense dark trunks rise vertically beyond the upper edge. The warm orange fox is a small but clear silhouette just left of center, tail lifted, caught in a shaft of pale gold morning light. A silver thread of water falls over mossy rocks beneath the bridge. In the foreground broad loose strokes of viridian, deep blue and crimson describe foxgloves, bracken and a fallen branch. In the distance the forest dissolves into soft layers of mint and lavender mist. A lively, painterly surface with broken color, thick buttery impasto in sunlit areas, fine bristle marks and visible dark ground. The painting fills the canvas. No signature.

### Ferry

1280 × 1920 · Seed 284192 · [Ideogram](../docs/assets/ferry-ideogram.webp) · [FLUX.3](../docs/assets/ferry-flux3.webp)

> Cinematic color photograph, a close vertical portrait of a woman in her early thirties on the open deck of an overnight ferry in the Aegean at sunset. She is turned away, then looks back over one shoulder directly into the lens with a small, unguarded smile. Tousled dark chestnut curls blown sideways by the sea breeze, a few flyaway strands backlit in gold. Hazel eyes, sun-kissed skin with a scattering of freckles, a small gold hoop earring. The high collar of her scarlet windbreaker frames her chin. Cool reflected sea light softly fills the shadows on her face. Behind her, a deep turquoise sea, a low distant island and a glittering path of light on the waves dissolve into soft bokeh. Tight head and shoulders composition with both eyes sharp, natural skin texture, the color and fine grain of a 1980s 35mm film still. No text.

### Summit

1280 × 1920 · Seed 781923 · [Ideogram](../docs/assets/summit-ideogram.webp) · [FLUX.3](../docs/assets/summit-flux3.webp)

> A vertical outdoor editorial photograph of a mountaineer pausing at first light high in the Alps. Tight portrait from the chest up, turned three quarters toward the right. A handsome weathered man in his late forties with thoughtful grey eyes, dark hair, a short salt-and-pepper beard flecked with frost and a burnt orange ribbed wool beanie. His faded midnight blue climbing jacket has the collar turned up. A coil of golden climbing rope rests on one shoulder. His eyes look toward a distant peak, a faint smile at the corner of his mouth. A thin blade of warm morning sunlight catches his cheekbone, beard and hat against the icy blue shade. Softly blurred jagged snow peaks and windblown spindrift in the background. Crisp natural detail, tangible cold air, rich shadows, unretouched medium format film photography. No lettering or visible brands.

## Repeat measurements

Before the main run we tested two Ideogram scenes with the same inputs while alternating between models. The shared system file cache did not consistently hold both sets of weights. The first canal run spent 14.39 s in ComfyUI’s CLIP loader, compared with 1.52 s after warming the active model files. The tables above use only the latter protocol. The [data file](showcase-b70.json) includes the exploratory checks separately under `ideogram_controls`.

| Scene | Initial ComfyUI | Measured ComfyUI | ComfyUI vs itself, RGB SSIM | Native Quality repeat | Native Speed repeat |
| --- | ---: | ---: | ---: | --- | --- |
| Canal | 72.62 s | 51.16 s | 0.8605 | Identical RGB | Identical RGB |
| Ferry | 52.48 s | 51.26 s | 0.9801 | Identical RGB | Identical RGB |

Prompt tokens, initial noise and schedules matched across the repeats for each scene. The differences between the ComfyUI images limit what a single reference can tell us about fidelity. The cause of the pixel variation was not isolated.

## Reproduce the benchmark

Use XE Imagen at `75bf338` or a compatible build, [both INT8 ConvRot manifests](../docs/QUICKSTART.md#optional-flux3-image-klein) and the [pinned ComfyUI revision](https://github.com/Comfy-Org/ComfyUI/tree/35415aed11de69d5aee991790e29648e3dabfacd). Set `M` to the prepared Ideogram manifest as in the quick start. Run the following in a Bash shell with jq and util-linux installed and the B70 free.

```sh
set -eo pipefail
out=$(mktemp -d)
export XE_IMAGEGEN_VERIFIED_CACHE="$out/verified"
mkdir -m 700 "$XE_IMAGEGEN_VERIFIED_CACHE"
build/xe-imagen verify "$M"
build/xe-imagen verify "$(dirname "$M")/flux3-int8.json"
for model in ideogram flux3; do
  manifest="$M"
  other="$(dirname "$M")/flux3-int8.json"
  if [[ $model == flux3 ]]; then
    manifest="$other"
    other="$M"
  fi
  if command -v fadvise >/dev/null; then
    while read -r inactive; do
      fadvise -a dontneed "$(dirname "$M")/$inactive"
    done < <(jq -r '.components | .encoder[0].path, .dit[0].path' "$other")
  fi
  mapfile -t paths < <(jq -r '.components[] | .[0].path' "$manifest")
  for name in radio canal ferry summit cliffs terraces forest; do
    job="$out/$model-$name.json"
    jq --arg name "$name" --arg model "$model" '
      [.[] | select(.name == $name) | . + {sampler:"euler"} +
       (if $model == "flux3" then {model:"flux3",steps:16,scheduler:"simple"}
        else {steps:12,scheduler:"ideogram4"} end)]' benchmarks/showcase.json > "$job"
    for profile in speed quality; do
      # Keep the active files in the OS cache, with no weights on the GPU.
      (
        cd "$(dirname "$M")"
        cat "${paths[@]}" >/dev/null
        fincore -bn -o RES,SIZE "${paths[@]}" | awk '$1 < $2 {exit 1} END {if (NR != 3) exit 1}'
      )
      build/xe-imagen generate "$M" @embedded "$out/$model-$name-$profile" \
        --jobs "$job" --mode "$profile"
    done
  done
done
```

- **Timing.** One observation per scene, model and configuration, with a new process and no resident weights for each image. All three component files for the active model were verified and resident in the OS file cache before each launch. Timing includes transfers to the GPU. First-time disk reads and SHA-256 verification can add time. XE Imagen uses `through_png_s + (preflight_ms + device_setup_ms) / 1000`. Use zero for a missing field. FLUX.3 already includes its device setup in the first job. ComfyUI timing starts with the first loader and ends at synchronized PNG save. Process startup, initial framework imports, queueing and the browser are excluded. Ratios divide mean times. Profiles are timed independently.
- **File cache.** The measurements ran in two groups, Ideogram first. Before each launch we advised the OS that the other model’s encoder and transformer pages could be discarded, read the active files if needed, and verified residency with `fincore`. The example uses `fadvise` when available, reads the files and stops if they are not fully resident. Initial exploratory runs mixed the two models, making loader timings dependent on disk reads. Those timings are excluded from the means.
- **Reference.** Use the [Ideogram graph](comfy-api.json) or [FLUX.3 graph](flux3-comfy-api.json). Set the text, seed, width and height from each job. For Ideogram also set the scheduler dimensions. The external runner called built-in nodes directly using PyTorch 2.15.0+xpu with the flags in [the results](showcase-b70.json). The Ideogram driver synchronizes after each node and checks placement. The FLUX driver synchronizes at stage boundaries. A normal UI session may cache loaders or use a different memory policy.
- **Coverage.** All 42 images were freshly rendered. The token sequence and FP32 sampling schedule were checked within each model, and the noise hashes were checked across all six outputs per scene.
- **Similarity.** The [metric](ssim.cpp) averages SSIM across RGB channels and valid 11 × 11 windows with Gaussian weights (σ = 1.5), population moments and range 255. Scores use original, unscaled PNGs. The data also records mean absolute error in 8-bit channel values and SHA-256 digests of the decoded RGB pixels.

```sh
c++ -O3 -std=c++20 benchmarks/ssim.cpp -lpng -o "$out/ssim"
"$out/ssim" /path/to/ideogram-canal-comfy.png "$out/ideogram-canal-speed/0-canal.png" --json
node benchmarks/showcase.mjs
```

The last command checks the workload and manifest digests, then redraws the original figures and the updated Speed comparison from the recorded data without using the GPU.

## Image pairs

Each pair uses the same prompt, seed and dimensions in **Quality**. Select a title to see the prompt.

| Ideogram 4.6 Dev | FLUX.3 Image Klein |
| :---: | :---: |
| ![Ideogram watercolor of a Venetian canal with a green boat and an ochre bridge](../docs/assets/canal-ideogram.webp) | ![FLUX watercolor of the same Venetian canal with a green boat and an ochre bridge](../docs/assets/canal-flux3.webp) |
| **[Venice after rain](#canal)** · Watercolor | Seed 25167 |
| ![Ideogram 3D rendering of an orange FM radio on a powder blue sweep](../docs/assets/radio-ideogram.webp) | ![FLUX 3D rendering of an orange FM radio on a powder blue sweep](../docs/assets/radio-flux3.webp) |
| **[FM 87.5](#radio)** · 3D product render | Seed 140703 |
| ![Ideogram landscape of a waterfall and a red-roofed house on the Faroe Islands](../docs/assets/cliffs-ideogram.webp) | ![FLUX landscape of a waterfall and a red-roofed house on the Faroe Islands](../docs/assets/cliffs-flux3.webp) |
| **[Faroe Islands](#cliffs)** · Landscape | Seed 702988 |
| ![Ideogram portrait of a passenger in a red windbreaker looking back on a ferry](../docs/assets/ferry-ideogram.webp) | ![FLUX portrait of a passenger in a red windbreaker looking back on a ferry](../docs/assets/ferry-flux3.webp) |
| **[Aegean crossing](#ferry)** · Film portrait | Seed 284192 |

<details>
<summary>Three more pairs · Rice terraces, forest in oils and a mountaineer at dawn</summary>

| Ideogram 4.6 Dev | FLUX.3 Image Klein |
| :---: | :---: |
| ![Ideogram landscape of water-filled terraces in northern Vietnam](../docs/assets/terraces-ideogram.webp) | ![FLUX landscape of water-filled terraces in northern Vietnam](../docs/assets/terraces-flux3.webp) |
| **[Monsoon light](#terraces)** · Landscape | Seed 410593 |
| ![Ideogram oil painting of a red fox crossing a log in a forest](../docs/assets/forest-ideogram.webp) | ![FLUX oil painting of a red fox crossing a log in a forest](../docs/assets/forest-flux3.webp) |
| **[Forest crossing](#forest)** · Oil on canvas | Seed 215302 |
| ![Ideogram portrait of a mountaineer in an orange hat at sunrise](../docs/assets/summit-ideogram.webp) | ![FLUX portrait of a mountaineer in an orange hat at sunrise](../docs/assets/summit-flux3.webp) |
| **[First light](#summit)** · Alpine portrait | Seed 781923 |

</details>
