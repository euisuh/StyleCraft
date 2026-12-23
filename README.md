# StyleCraft

Transfer the colors and textures of a style image onto a photo with PyTorch and pretrained VGG-19. StyleCraft uses CUDA when available and runs on CPU otherwise.

```sh
python -m pip install -r requirements.txt
python main.py assets/newjeans-omg.jpeg assets/les-demoiselles-davignon.jpeg result.jpeg
```

The first run downloads the ImageNet VGG-19 weights (about 548 MB). [Torchvision VGG-19 documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.vgg19.html)

## Results

| Content | Style | Default blend | More content detail |
| --- | --- | --- | --- |
| <img src="assets/newjeans-omg.jpeg" alt="NewJeans photo" width="200"> | <img src="assets/les-demoiselles-davignon.jpeg" alt="Les Demoiselles d’Avignon painting" width="125"> | <img src="assets/out1.jpeg" alt="Stylized photo at the default style weight" width="200"> | <img src="assets/out.jpeg" alt="Stylized photo with a lower style weight" width="200"> |

Both samples use `--size 192 --steps 150`. The left result uses the default loss weights. The right result uses `--style-weight 100000`.

## Tuning

- For a quick preview, use `--size 192 --steps 50`.
- For a stronger style, increase `--style-weight` or decrease `--content-weight`. Their defaults are `1000000` and `1`. Adam uses `--lr 0.02` and `--steps 300` by default. `--iters` is an alias for `--steps`.
- To change the texture scale, adjust `--style-scale`. The content short side defaults to `--size 512`. The style short side defaults to half that size. Both resizes preserve aspect ratio.
- Use `--init noise --seed 7` to repeat the noise initialization. The default starts from the content image.

Each resized short side must be 16–1024 px. Style inputs need at least 64 px on each side. Each input is limited to 16 million pixels before resize and 1,048,576 pixels after resize. For a large or very wide image, reduce the requested size or crop the source.

## Progress GIF

```sh
python main.py assets/newjeans-omg.jpeg assets/les-demoiselles-davignon.jpeg \
  result.jpeg --size 192 --steps 150 --save-every 15
python progress_gif.py result.jpeg.frames progress.gif
```

`--save-every` writes the initial state, every Nth step, and the final state as PNGs to a new directory next to the output. Use a fresh output name to keep an earlier run's frames. The GIF script sorts checkpoints by step and fits them within 480 × 480 px.

![Optimization from the original photo to the stylized result](assets/progress.gif)

## Method

StyleCraft follows [Gatys et al.](https://arxiv.org/abs/1508.06576). A frozen VGG-19 with average pooling extracts the reference features once. The optimizer updates the output pixels using the content loss at `conv4_1` and the style loss across five VGG blocks. Each Gram matrix is normalized by its own channel count and spatial area. Pixel values stay within the valid RGB range, and export reverses ImageNet normalization before conversion.

## Development

```sh
python -m pip install -r requirements.txt pytest ruff
python -m pytest -q
python -m ruff check .
```

GitHub Actions runs both checks with CPU PyTorch. The tests use a small model and run without downloading weights.

[MIT license](LICENSE)
