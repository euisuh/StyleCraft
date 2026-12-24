import os

import pytest
import torch
from PIL import Image

from stylecraft import core, images, model, pipeline

pytestmark = pytest.mark.skipif(
    not os.environ.get("STYLECRAFT_REAL_VGG"),
    reason="set STYLECRAFT_REAL_VGG=1 to download and run the real VGG-19",
)


def test_real_vgg_features_and_loss_decrease():
    vgg = model.load_model()
    generator = torch.Generator().manual_seed(0)
    content = torch.rand(1, 3, 32, 32, generator=generator)
    style = torch.rand(1, 3, 32, 32, generator=generator)
    features = core.get_features(content, vgg)
    assert [f.shape[1] for f in features.values()] == [64, 128, 256, 512, 512]

    def style_loss(image):
        ref = core.get_features(style, vgg)
        got = core.get_features(image, vgg)
        return sum(
            (core.gram_matrix(got[k]) - core.gram_matrix(ref[k])).square().mean()
            for k in ref
        )

    with torch.no_grad():
        before = style_loss(content)
    result = core.stylize(content, style, vgg, steps=3, progress=False)
    with torch.no_grad():
        assert style_loss(result) < before


def test_real_vgg_lbfgs_coarse_to_fine_preserve_color(tmp_path):
    content_path, style_path = tmp_path / "content.png", tmp_path / "style.png"
    generator = torch.Generator().manual_seed(1)
    for path, color in ((content_path, (200, 120, 60)), (style_path, (30, 60, 200))):
        noise = (torch.rand(3, 64, 64, generator=generator) * 80).to(torch.uint8)
        base = torch.tensor(color, dtype=torch.uint8).view(3, 1, 1) // 2
        pixels = (noise + base).permute(1, 2, 0).numpy()
        Image.fromarray(pixels).save(path)
    output = tmp_path / "out.png"
    pipeline.transfer(
        content_path,
        style_path,
        output,
        steps=3,
        size=48,
        style_scale=1.0,
        coarse_sizes=(32,),
        optimizer_name="lbfgs",
        preserve_color=True,
        device=os.environ.get("STYLECRAFT_DEVICE", "cpu"),
    )
    result = images.load_image(output, 48)
    content = images.load_image(content_path, 48)
    assert torch.isfinite(result).all()

    # Chroma comes from the content image; the loss is on luminance only.
    mean, std = images.normalization_stats(result)

    def to_rgb(tensor):
        return tensor * std + mean

    def chroma(tensor):
        return to_rgb(tensor) - images.luminance(to_rgb(tensor))

    assert (chroma(result) - chroma(content)).abs().mean() < 0.03

    vgg = model.load_model()

    def loss(image):
        gray = images.NORMALIZE(images.luminance(to_rgb(image)).expand_as(image))
        got = core.get_features(gray, vgg)
        ref = core.get_features(style_gray, vgg)
        return sum(
            core.STYLE_WEIGHTS[k]
            * (core.gram_matrix(got[k]) - core.gram_matrix(ref[k])).square().mean()
            for k in ref
        )

    style = images.load_image(style_path, 48)
    style_gray = images.NORMALIZE(images.luminance(to_rgb(style)).expand_as(style))
    with torch.no_grad():
        assert loss(result) < loss(content)
