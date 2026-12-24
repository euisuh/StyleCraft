import os

import pytest
import torch

from stylecraft import core, model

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
