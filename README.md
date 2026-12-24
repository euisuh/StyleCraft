# StyleCraft

[![CI](https://github.com/euisuh/StyleCraft/actions/workflows/ci.yml/badge.svg)](https://github.com/euisuh/StyleCraft/actions/workflows/ci.yml)

Transfer the colors and textures of a style image onto a photo with PyTorch and pretrained VGG-19. StyleCraft started as a course project on CUDA libraries.

| Content | Style | Default blend | More content detail |
| --- | --- | --- | --- |
| <img src="assets/blue-marble.jpeg" alt="NASA Blue Marble image" width="200"> | <img src="assets/starry-night.jpeg" alt="The Starry Night by Vincent van Gogh" width="125"> | <img src="assets/out1.jpeg" alt="Stylized photo at the default style weight" width="200"> | <img src="assets/out.jpeg" alt="Stylized photo with a lower style weight" width="200"> |

Demo sources are public-domain images. *Blue Marble* is credited to NASA/NOAA/GSFC/Suomi NPP/VIIRS/Norman Kuring. *The Starry Night* is by Vincent van Gogh, digitized by Google Art Project. [Blue Marble source and rights](https://commons.wikimedia.org/wiki/File:Blue_Marble.jpg) · [The Starry Night source and rights](https://commons.wikimedia.org/wiki/File:Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg)

Both samples use `--size 192 --steps 150`. The left result uses the default loss weights. The right result uses `--style-weight 100000`.

![Optimization from the original photo to the stylized result](assets/progress.gif)

## Install

Use Python 3.11 or newer. CI runs Python 3.11–3.13 on Linux and Python 3.12 on macOS.

```sh
python -m pip install git+https://github.com/euisuh/StyleCraft
# Or run directly with uv
uvx --from git+https://github.com/euisuh/StyleCraft stylecraft content.jpg style.jpg result.png
```

`python -m stylecraft` also runs the installed CLI. Tagged wheels are distributed via [GitHub Releases](https://github.com/euisuh/StyleCraft/releases). The Git install above works directly from the source repository.

For a local checkout:

**Linux CPU only**

```sh
python -m pip install "torch>=2.6,<3" "torchvision>=0.21" --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
```

**CUDA or macOS**

```sh
python -m pip install .
```

StyleCraft selects CUDA, Apple Silicon MPS, then CPU in that order. Use `--device cuda`, `--device mps`, or `--device cpu` to select a backend explicitly.

```sh
stylecraft assets/blue-marble.jpeg assets/starry-night.jpeg result.jpeg
```

The first run downloads the ImageNet VGG-19 weights (about 548 MB). StyleCraft verifies the SHA-256 checksum before loading downloaded or cached weights. [Torchvision VGG-19 documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.vgg19.html)

## Tuning

- For a quick preview, use `--size 192 --steps 50`.
- For a stronger style, increase `--style-weight` or decrease `--content-weight`. Their defaults are `1000000` and `1`. Adam uses `--lr 0.02` and `--steps 300` by default. `--iters` is an alias for `--steps`.
- To change the texture scale, adjust `--style-scale`. The content short side defaults to `--size 512`. The style short side defaults to half that size. Both resizes preserve aspect ratio.
- Use `--preserve-color` to transfer luminance texture while keeping the content image’s colors. For example, run `stylecraft content.jpg style.jpg result.png --preserve-color`.
- Use `--init noise --seed 7` to repeat the noise initialization; the seeded noise is generated on the CPU, so it matches on CUDA, MPS and CPU. Ctrl-C exits with status 130. The default starts from the content image.

Each resized short side must be 16–1024 px. The maximum depends on aspect ratio because the resized image must also fit within 1,048,576 pixels. A square can use 1024 px, while a 4:3 image can use up to 887 px. Style inputs need at least 64 px on each side. Each input is limited to 80 MiB of encoded data and 16 million pixels before resize.

Inputs can be PNG, JPEG, WebP, BMP, GIF, or TIFF. Animated or multi-page inputs use the first frame. StyleCraft applies EXIF orientation and composites transparency onto white before resizing. Unsigned 16-bit grayscale uses the full 0–65,535 range. Signed integer and float grayscale scale against the image peak, with a minimum white point of 255 and 1.0, respectively. Negative values map to black. Output can be PNG, JPEG, WebP, BMP, or TIFF. JPEG and WebP also limit each side to 65,500 and 16,383 pixels, respectively.

## Coarse-to-fine optimization

```sh
stylecraft assets/blue-marble.jpeg assets/starry-night.jpeg result.png \
  --coarse-size 192 --coarse-size 256 --size 512 --steps 25 \
  --optimizer lbfgs --tv-weight 0.1
```

Repeat `--coarse-size` in ascending order to run smaller stages before `--size`. Each stage runs `--steps` optimizer steps. StyleCraft upsamples the preceding result to initialize each later stage. `--optimizer lbfgs` uses a default learning rate of 1.0 and may evaluate the loss several times per step. The progress bar shows the loss returned by the optimizer for each step. RGB clamping after each step can make L-BFGS curvature history less accurate near saturated pixels. `--tv-weight` penalizes abrupt changes between neighboring pixels and defaults to zero.

Wall time for the demo pair on an Apple Silicon CPU with four OpenMP threads, PyTorch 2.10, and cached weights. Each row uses 50 optimizer steps in total.

| Optimizer | Short sides and steps | Wall time |
| --- | --- | ---: |
| Adam | 192 px × 50 | 8.8 s |
| Adam | 96 px × 25, then 192 px × 25 | 5.1 s |
| L-BFGS | 96 px × 25, then 192 px × 25 | 15.0 s |

## Progress GIF

```sh
stylecraft assets/blue-marble.jpeg assets/starry-night.jpeg \
  result.jpeg --size 192 --steps 150 --save-every 15
stylecraft-gif result.jpeg.frames progress.gif
```

`--save-every` writes the initial state, every Nth step, and the final state as PNGs to a new directory next to the output. Use a fresh output name to keep an earlier run's frames. The GIF script sorts checkpoints by step and fits them onto a shared canvas within 480 × 480 px. Each PNG checkpoint can contain up to 8 MiB of encoded data and 1,048,576 pixels. The script evenly samples up to 120 frames, retaining the first and last. Multi-resolution runs include the last checkpoint of each stage.

## Method

StyleCraft follows [Gatys et al.](https://arxiv.org/abs/1508.06576). A frozen VGG-19 with average pooling extracts the reference features once per resolution. The optimizer updates the output pixels using the content loss at `conv4_1` and the style loss across five VGG blocks. Each Gram matrix is normalized by its own channel count and spatial area. Updates are clamped to the valid RGB range, and export reverses ImageNet normalization before conversion.

## Python API

```python
from stylecraft import transfer

transfer(
    "content.jpg",
    "style.jpg",
    "result.png",
    size=192,
    coarse_sizes=(96,),
    steps=25,
    preserve_color=True,
    device="auto",
)
```

For tensor workflows, import `load_model`, `load_image`, `stylize`, and `save_image` from `stylecraft`. Adam defaults to a learning rate of 0.02 and L-BFGS to 1.0 in both the CLI and Python API. Use `--quiet` in the CLI or `progress=False` in `stylize()` to suppress the progress bar. `transfer()` is quiet by default. `stylize()` switches the model you pass to eval mode and freezes its parameters in place; pass a `copy.deepcopy` if you share it with training code.

## Backend benchmark

From a local checkout on Linux, macOS, or Windows, run each available backend in a separate process. The first run downloads and caches the VGG-19 weights if needed.

```sh
python -m benchmarks.compare cpu cpu.png --report cpu.json
python -m benchmarks.compare cuda cuda.png --report cuda.json
python -m benchmarks.compare mps mps.png --report mps.json
python -m benchmarks.report cpu.json cuda.json mps.json > benchmark.html
```

Open `benchmark.html` locally to compare previews, timing, memory, and luminance [SSIM](https://ece.uwaterloo.ca/~z70wang/publications/ssim.pdf) using uniform 8 × 8 windows. The first JSON file supplies the reference. A score of 1 means identical luminance. Generate the HTML in your working directory so preview links resolve. Reports accept JSON files up to 16 KiB and opaque, still PNGs up to 8 MiB and 1,048,576 pixels with at most 8 bits per channel.

The benchmark times 50 Adam steps at a 192 px content short side with four CPU threads, after loading the model and images and running two warm-up steps. It synchronizes accelerators around timing and writes the final trial's PNG afterward. Use `--trials 6` to record timings for six repetitions in the same process and display their median. With six or more trials, the report shows the observed minimum and maximum as a conservative confidence interval for the median, with at least 95% coverage for independent trials under stable conditions. Host memory is the process lifetime peak through optimization, including setup, and is unavailable on Windows. Device memory is peak PyTorch allocation across trials on CUDA and end-of-run driver allocation on MPS. Compare backend runtimes on the same machine and code revision.

`--report` stores the PNG path relative to the JSON when possible. Keep the PNG alongside the JSON for portable reports. For trusted local JSON that contains absolute paths or paths outside its directory, pass `--allow-external-output` to the report command. See the [community benchmark registry](benchmarks/submissions/README.md) for the dashboard and regression comparisons.

## Development

```sh
python -m pip install . pytest ruff==0.17.8
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python -m pip wheel --no-deps .
```

GitHub Actions builds and installs the wheel, checks the installed commands and runs package tests outside the checkout, and checks lint and formatting. Tests run offline with a small model and a randomly initialized VGG-19. A separate `real-vgg` job downloads the real weights and runs Adam, and L-BFGS with coarse-to-fine and `--preserve-color`; the release workflow requires it to pass before publishing.

## Releasing

Once the release changes are merged, tag the merged commit with the package version (for example, `v0.1.0`). The tag workflow checks the installed version, runs the test and lint gates, and publishes the tested wheel to GitHub Releases and PyPI. Before the first tag, configure the GitHub `pypi` environment and register a PyPI Trusted Publisher for `euisuh/StyleCraft`, workflow `release.yml`, environment `pypi`. [PyPI first-release setup](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)

The release uses the hash-locked wheels in `.github/requirements-release.txt` for Ubuntu x86-64 and Python 3.12. When updating the lock, resolve `.github/requirements-release.in` on that target with `python -m pip install --dry-run --ignore-installed --only-binary=:all: --report resolution.json -r .github/requirements-release.in`. Pin each resolved version (keep the direct URLs for the CPU wheels) and copy its wheel SHA-256 from `download_info.archive_info.hashes`. Verify with `python -m pip install --require-hashes --only-binary=:all: -r .github/requirements-release.txt` in a fresh environment.

[MIT license](LICENSE)
