from pathlib import Path

import pytest
import torch
from PIL import Image
from torch import nn

from stylecraft import cli, core, pipeline
from stylecraft.gif import cli as gif_cli
from stylecraft.images import (
    load_image,
    normalization_stats,
    save_image,
    tensor_to_image,
)


def test_rgb_round_trip_and_clipping(tmp_path):
    source = tmp_path / "input.png"
    output = tmp_path / "output.png"
    colors = [(0, 127, 255), (20, 100, 220), (255, 0, 127), (73, 214, 18)]
    with Image.new("RGB", (2, 2)) as image:
        image.putdata(colors)
        image.save(source)

    tensor = load_image(source, size=2).requires_grad_()
    save_image(tensor, output)
    with Image.open(output) as image:
        for index, expected in enumerate(colors):
            assert image.getpixel((index % 2, index // 2)) == pytest.approx(
                expected, abs=2
            )

    values = torch.tensor([-1.5, 0.5, 2.0]).view(3, 1, 1)
    mean, std = normalization_stats(values)
    assert tensor_to_image(((values - mean) / std).requires_grad_()).getpixel(
        (0, 0)
    ) == (0, 127, 255)


def test_gram_matrix():
    features = torch.arange(1, 9, dtype=torch.float32).reshape(1, 2, 2, 2)
    expected = torch.tensor([[30, 70], [70, 174]]) / 8
    torch.testing.assert_close(core.gram_matrix(features), expected)
    torch.testing.assert_close(core.gram_matrix(features.reshape(1, 2, 1, 4)), expected)


def tiny_model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        return nn.Sequential(nn.Conv2d(3, 3, 1), *(nn.Identity() for _ in range(29)))


def test_two_steps_reduce_loss_without_model_gradients():
    model = tiny_model()
    content = torch.zeros(1, 3, 8, 12)
    style = torch.full((1, 3, 12, 8), 0.5)

    def loss(image):
        with torch.no_grad():
            style_gram = core.gram_matrix(model(style))
            return (core.gram_matrix(model(image)) - style_gram).square().mean()

    target = core.stylize(content, style, model, steps=2)
    assert loss(target) < loss(content)
    assert all(
        parameter.grad is None and not parameter.requires_grad
        for parameter in model.parameters()
    )
    target = core.stylize(content, style, model, steps=2, lr=100)
    mean, std = normalization_stats(target)
    rgb = target * std + mean
    assert rgb.min() >= -1e-6 and rgb.max() <= 1 + 1e-6


def test_cpu_cli_and_progress_gif(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(pipeline, "load_model", tiny_model)
    output = tmp_path / "out.png"
    assets = Path(__file__).resolve().parents[1] / "assets"
    inputs = [str(assets / name) for name in ("blue-marble.jpeg", "starry-night.jpeg")]
    options = [
        "--device",
        "cpu",
        "--iters",
        "2",
        "--size",
        "64",
        "--init",
        "noise",
        "--seed",
        "7",
    ]
    cli.cli([*inputs, str(output), *options, "--save-every", "3"])
    replay = tmp_path / "replay.png"
    cli.cli([*inputs, str(replay), *options])
    assert replay.read_bytes() == output.read_bytes()
    with Image.open(output) as result:
        assert min(result.size) == 64
        assert all(
            low < high and low < 250 and high > 5 for low, high in result.getextrema()
        )

    frames = tmp_path / "out.png.frames"
    assert sorted(path.name for path in frames.iterdir()) == [
        "step-000000.png",
        "step-000002.png",
    ]
    assert (frames / "step-000002.png").read_bytes() == output.read_bytes()
    animation = tmp_path / "progress.gif"
    gif_cli([str(frames), str(animation)])
    with Image.open(animation) as gif:
        assert gif.n_frames == 2


@pytest.mark.parametrize(
    ("content", "style", "output", "error"),
    [
        ("missing.png", "style.png", "out.png", "input image does not exist"),
        ("content.png", "style.png", "out.xyz", "unsupported output extension"),
        ("content.png", "style.png", "out.xbm", "unsupported output extension"),
        ("content.png", "style.png", "out.msp", "unsupported output extension"),
        ("content.png", "style.png", "missing/out.png", "existing directory"),
        ("content.png", "style.png", "content.png", "overwrite input"),
        ("skinny.png", "style.png", "out.png", "resized image exceeds"),
        ("content.png", "small.png", "out.png", "each side must be at least 64"),
        ("large.png", "style.png", "out.png", "input exceeds"),
    ],
)
def test_cli_rejects_invalid_jobs_before_loading_model(
    tmp_path,
    monkeypatch,
    capsys,
    content,
    style,
    output,
    error,
):
    for name, size in [
        ("content.png", (64, 64)),
        ("style.png", (64, 64)),
        ("skinny.png", (1, 1024)),
        ("small.png", (63, 100)),
        ("large.png", (4001, 4000)),
    ]:
        Image.new("1", size).save(tmp_path / name)
    monkeypatch.setattr(
        pipeline, "load_model", lambda: pytest.fail("loaded model before validation")
    )
    with pytest.raises(SystemExit) as exc:
        cli.cli([str(tmp_path / name) for name in (content, style, output)])
    assert exc.value.code == 2
    assert error in capsys.readouterr().err
