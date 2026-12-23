# StyleCraft

[![CI](https://github.com/euisuh/StyleCraft/actions/workflows/ci.yml/badge.svg)](https://github.com/euisuh/StyleCraft/actions/workflows/ci.yml)

Transfer the colors and textures of a style image onto a photo with PyTorch and pretrained VGG-19. StyleCraft started as a course project on CUDA libraries.

## Install

Use Python 3.10 or newer. CI runs on Python 3.10, 3.12, and 3.13.

```sh
python -m pip install git+https://github.com/euisuh/StyleCraft
# Or run directly with uv
uvx --from git+https://github.com/euisuh/StyleCraft stylecraft content.jpg style.jpg result.png
```

`python -m stylecraft` also runs the installed CLI. Tagged wheels are available through [GitHub Releases](https://github.com/euisuh/StyleCraft/releases) once published.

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

## Results

| Content | Style | Default blend | More content detail |
| --- | --- | --- | --- |
| <img src="assets/blue-marble.jpeg" alt="NASA Blue Marble image" width="200"> | <img src="assets/starry-night.jpeg" alt="The Starry Night by Vincent van Gogh" width="125"> | <img src="assets/out1.jpeg" alt="Stylized photo at the default style weight" width="200"> | <img src="assets/out.jpeg" alt="Stylized photo with a lower style weight" width="200"> |

Demo sources are public-domain images. *Blue Marble* is credited to NASA/NOAA/GSFC/Suomi NPP/VIIRS/Norman Kuring. *The Starry Night* is by Vincent van Gogh, digitized by Google Art Project. [Blue Marble source and rights](https://commons.wikimedia.org/wiki/File:Blue_Marble.jpg) · [The Starry Night source and rights](https://commons.wikimedia.org/wiki/File:Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg)

Both samples use `--size 192 --steps 150`. The left result uses the default loss weights. The right result uses `--style-weight 100000`.

## Tuning

- For a quick preview, use `--size 192 --steps 50`.
- For a stronger style, increase `--style-weight` or decrease `--content-weight`. Their defaults are `1000000` and `1`. Adam uses `--lr 0.02` and `--steps 300` by default. `--iters` is an alias for `--steps`.
- To change the texture scale, adjust `--style-scale`. The content short side defaults to `--size 512`. The style short side defaults to half that size. Both resizes preserve aspect ratio.
- Use `--preserve-color` to transfer luminance texture while keeping the content image’s colors. For example, run `stylecraft content.jpg style.jpg result.png --preserve-color`.
- Use `--init noise --seed 7` to repeat the noise initialization. The default starts from the content image.

Each resized short side must be 16–1024 px. Style inputs need at least 64 px on each side. Each input is limited to 80 MiB of encoded data, 16 million pixels before resize and 1,048,576 pixels after resize. For a large or very wide image, reduce the requested size or crop the source.

Inputs can be PNG, JPEG, WebP, BMP, GIF, or TIFF. Animated or multi-page inputs use the first frame. StyleCraft applies EXIF orientation and composites transparency onto white before resizing. Output can be PNG, JPEG, WebP, BMP, or TIFF. JPEG and WebP also limit each side to 65,500 and 16,383 pixels, respectively.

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

`--save-every` writes the initial state, every Nth step, and the final state as PNGs to a new directory next to the output. Use a fresh output name to keep an earlier run's frames. The GIF script sorts checkpoints by step and fits them onto a shared canvas within 480 × 480 px. It accepts PNG checkpoints up to 1,048,576 pixels each and evenly samples up to 120 frames, retaining the first and last. Multi-resolution runs include the last checkpoint of each stage.

![Optimization from the original photo to the stylized result](assets/progress.gif)

## Method

StyleCraft follows [Gatys et al.](https://arxiv.org/abs/1508.06576). A frozen VGG-19 with average pooling extracts the reference features once per resolution. The optimizer updates the output pixels using the content loss at `conv4_1` and the style loss across five VGG blocks. Each Gram matrix is normalized by its own channel count and spatial area. Updates are clamped to the valid RGB range, and export reverses ImageNet normalization before conversion.

## Python API

```python
from stylecraft import stylize
from stylecraft.cli import load_model
from stylecraft.images import load_image, save_image

content = load_image("content.jpg", size=192)
style = load_image("style.jpg", size=96, min_side=64)
save_image(stylize(content, style, load_model(), steps=50), "result.png")
```

## Development

```sh
python -m pip install . pytest ruff
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python -m pip wheel --no-deps .
```

GitHub Actions builds and installs the wheel with CPU PyTorch, checks the installed commands outside the checkout, and runs tests, lint, and formatting. Tests run offline with a small model and a randomly initialized VGG-19.

[MIT license](LICENSE)
