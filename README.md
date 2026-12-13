# reForge-RES4LYF

Standalone [stable-diffusion-webui-reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge) extension porting the mathematical sampling and scheduler core of [ClownsharkBatwing/RES4LYF](https://github.com/ClownsharkBatwing/RES4LYF) (base upstream commit `cb2c312d979b3ab4aaca97a3b70f892f4be554f4`).

This fork also includes selected fixes by drozbay from RES4LYF 1.2.3. [4da460172](https://github.com/ClownsharkBatwing/RES4LYF/commit/4da4601729ca5dec1a7e3bfe20c40df631980eaf) fixes mixed-precision WCT guides, multistep detail boost and sampler swaps based on an error threshold. [2e1354f7f](https://github.com/ClownsharkBatwing/RES4LYF/commit/2e1354f7ffa2cb2e94632b47df158b53ef341f17) isolates Laplacian and Student's t noise generation from the global RNG. PyWavelets remains optional.

## Features

- **Classic & Native Family Support**: Runs seamlessly on both classic UNet pipelines (SD 1.5, SD 2, SDXL) and reForge native ComfyUI families (Anima, Flux.2, MOSS-Image, Ideogram 4.6, Video, and Audio tabs).
- **Curated Defaults + Full Library Unlock**:
  - **18 curated samplers enabled by default**: `RES 2M`, `RES 3M`, `RES 2S`, `RES 3S`, `RES 5S`, `RES 6S`, their `_ODE` variants, `DEIS 2M`, `DEIS 3M`, `DEIS 2M ODE`, `DEIS 3M ODE`, `RES 2S Stable`, and `RES 4S Krogstad`.
  - **5 curated schedulers enabled by default**: `Bong Tangent`, `Beta 57`, `Simple Exponential`, `Tan`, and `Tan 2-Stage`.
  - Enable the remaining **108 Runge-Kutta / exponential / multistep / hybrid / linear / diagonally & fully implicit samplers** (`RES4LYF: ...`) and **17 extended schedulers** in **Settings -> RES4LYF** (`Reload UI`).
- **ClownsharKSampler Controls (`RES4LYF` accordion)**: Per-generation overrides for `ETA`, `ETA Substep`, `S Noise`, `D Noise`, SDE & substep noise generators (`gaussian`, `brownian`, `fractal`, `perlin`, `studentt`, `laplacian`, `uniform`, `wavelet`, pyramid/spectral variants) and SDE noise modes (`hard`, `soft`, `lorentzian`, `vpsde`, `er4`, etc.), `Momentum`, `Implicit Steps`, `Implicit Type`, `Bongmath`, and raw `Extra Options` with infotext copy/paste support.
- **Clean Integration**: Isolated shim without `PromptServer`/`comfy_api` dependencies and without global `comfy.model_sampling.time_snr_shift` monkey patching.

## Installation

1. Open the **Extensions -> Install from URL** tab in reForge (or clone into `extensions/`):
   ```bash
   git clone https://github.com/Panchovix/reForge-RES4LYF.git extensions/reForge-RES4LYF
   ```
2. Restart or reload the WebUI (`install.py` installs optional `PyWavelets` with `--no-deps` for wavelet noise support).

## License

Derived from [ClownsharkBatwing/RES4LYF](https://github.com/ClownsharkBatwing/RES4LYF). Licensed under AGPL-3.0 with upstream's additional terms prohibiting commercial service use without permission; see [LICENSE](LICENSE).
