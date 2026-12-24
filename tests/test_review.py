import hashlib
import os
import pickle
import stat
from pathlib import Path

import pytest
import torch
from PIL import Image
from test_core import tiny_model
from torch import nn

from stylecraft import cli, core, pipeline
from stylecraft import gif as progress_gif
from stylecraft import model as vgg_model
from stylecraft.images import load_image, save_image, tensor_to_image


def test_exif_orientation(tmp_path):
    path = tmp_path / "photo.png"
    image = Image.new("RGB", (64, 32), "red")
    image.paste("blue", (0, 0, 32, 32))
    exif = image.getexif()
    exif[0x0112] = 6
    image.save(path, exif=exif)
    result = tensor_to_image(load_image(path, size=32))
    assert result.size == (32, 64)
    assert result.getpixel((16, 16)) == pytest.approx((0, 0, 255), abs=1)
    assert result.getpixel((16, 48)) == pytest.approx((255, 0, 0), abs=1)


@pytest.mark.parametrize("mode", ["RGBA", "P"])
def test_transparency_composites_onto_white(tmp_path, mode):
    path = tmp_path / "transparent.png"
    image = Image.new("RGBA", (16, 16), (0, 0, 0, 0)).convert(mode)
    image.save(path)
    result = tensor_to_image(load_image(path, size=16))
    assert result.getpixel((0, 0)) == pytest.approx((255, 255, 255), abs=1)


def test_failed_encoding_preserves_destination(tmp_path, monkeypatch):
    output = tmp_path / "result.png"
    output.write_bytes(b"previous result")

    def fail(_image, handle, **_):
        handle.write(b"partial encoding")
        raise OSError("encode failed")

    monkeypatch.setattr(Image.Image, "save", fail)
    with pytest.raises(OSError, match="encode failed"):
        save_image(torch.zeros(1, 3, 2, 2), output)
    assert output.read_bytes() == b"previous result"
    assert list(tmp_path.iterdir()) == [output]


def test_decoder_allowlists(tmp_path, capsys):
    path = tmp_path / "step-000000.png"
    Image.new("1", (16, 16)).save(path, format="PPM")
    with pytest.raises(OSError):
        load_image(path)
    Image.new("RGB", (16, 16)).save(path, format="JPEG")
    with pytest.raises(SystemExit, match="2"):
        progress_gif.cli([str(tmp_path), str(tmp_path / "out.gif")])
    assert "cannot identify image" in capsys.readouterr().err


def test_gif_samples_and_rejects_oversized_checkpoints(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(progress_gif, "MAX_FRAMES", 3)
    for index in range(5):
        Image.new("RGB", (16, 16), (index * 50, 0, 0)).save(
            tmp_path / f"step-{index:06}.png"
        )
    output = tmp_path / "out.gif"
    progress_gif.cli([str(tmp_path), str(output)])
    with Image.open(output) as gif:
        assert gif.n_frames == 3
        for index, red in enumerate((0, 100, 200)):
            gif.seek(index)
            assert gif.convert("RGB").getpixel((0, 0)) == (red, 0, 0)

    Image.new("1", (1025, 1024)).save(tmp_path / "step-000004.png")
    with pytest.raises(SystemExit, match="2"):
        progress_gif.cli([str(tmp_path), str(output)])
    assert "checkpoint exceeds" in capsys.readouterr().err


def test_gif_encoded_limit_precedes_decoder(tmp_path, monkeypatch, capsys):
    from PIL.PngImagePlugin import PngInfo

    metadata = PngInfo()
    metadata.add_text("Comment", "x" * 1024)
    Image.new("RGB", (16, 16)).save(tmp_path / "step-000000.png", pnginfo=metadata)
    monkeypatch.setattr(progress_gif, "MAX_FRAME_BYTES", 1024)
    monkeypatch.setattr(Image, "open", lambda *_, **__: pytest.fail("opened decoder"))
    output = tmp_path / "out.gif"
    with pytest.raises(SystemExit, match="2"):
        progress_gif.cli([str(tmp_path), str(output)])
    assert "checkpoint exceeds 1,024 encoded bytes" in capsys.readouterr().err
    assert not output.exists()


def test_device_priority(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert pipeline.resolve_device("auto") == "mps"
    assert pipeline.resolve_device("cpu") == "cpu"
    with pytest.raises(ValueError, match="unavailable"):
        pipeline.resolve_device("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert pipeline.resolve_device("auto") == "cuda"
    assert pipeline.resolve_device("mps") == "mps"


@pytest.fixture
def job(tmp_path):
    source = tmp_path / "input.png"
    Image.new("RGB", (96, 64), "#336699").save(source)
    return [str(source), str(source), str(tmp_path / "result.png"), "--device", "cpu"]


def test_weight_failure_allows_retry(job, tmp_path, monkeypatch, capsys):
    def fail(**_):
        raise RuntimeError("hash mismatch")

    monkeypatch.setattr(pipeline, "load_model", fail)
    args = [*job, "--size", "32", "--steps", "1", "--save-every", "1"]
    with pytest.raises(SystemExit, match="2"):
        cli.cli(args)
    assert "could not load VGG-19 weights: hash mismatch" in capsys.readouterr().err
    assert not (tmp_path / "result.png.frames").exists()
    monkeypatch.setattr(pipeline, "load_model", tiny_model)
    cli.cli(args)
    assert (tmp_path / "result.png").is_file()


def test_interrupted_run_removes_initial_checkpoint(job, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pipeline, "load_model", tiny_model)

    def interrupt(_steps):
        raise KeyboardInterrupt

    monkeypatch.setattr(core, "tqdm", interrupt)
    with pytest.raises(SystemExit) as exit_info:
        cli.cli([*job, "--size", "32", "--save-every", "1"])
    assert exit_info.value.code == 130
    assert "interrupted" in capsys.readouterr().err
    assert not (tmp_path / "result.png.frames").exists()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--lr", "1e100"], "fit in float32"),
        (["--seed", "7"], "--seed requires --init noise"),
        (["--size", "64", "--coarse-size", "64"], "strictly increase"),
    ],
)
def test_incompatible_options(job, options, message, capsys):
    with pytest.raises(SystemExit, match="2"):
        cli.cli([*job, *options])
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("optimizer_name", ["adam", "lbfgs"])
def test_content_loss_reduces_error(optimizer_name):
    model = nn.Sequential(*(nn.Identity() for _ in range(30)))
    content = torch.zeros(1, 3, 8, 8)
    initial = torch.ones_like(content)
    result = core.stylize(
        content,
        content,
        model,
        initial=initial,
        style_weight=0,
        steps=3,
        lr=0.5,
        optimizer_name=optimizer_name,
    )
    assert result.square().mean() < initial.square().mean()


def test_multiresolution_warm_start_and_checkpoints(job, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "load_model", tiny_model)
    original = core.stylize
    starts = []
    results = []

    def observe(content, style, model, **kwargs):
        starts.append(kwargs["initial"])
        results.append(original(content, style, model, **kwargs))
        return results[-1]

    monkeypatch.setattr(pipeline, "stylize", observe)
    cli.cli(
        [
            *job,
            "--coarse-size",
            "32",
            "--size",
            "64",
            "--steps",
            "1",
            "--optimizer",
            "lbfgs",
            "--init",
            "noise",
            "--seed",
            "7",
            "--tv-weight",
            "0.1",
            "--save-every",
            "3",
        ]
    )
    assert starts[0] is None
    torch.testing.assert_close(
        starts[1],
        torch.nn.functional.interpolate(
            results[0],
            size=(64, 96),
            mode="bilinear",
            align_corners=False,
        ),
    )
    frames = tmp_path / "result.png.frames"
    assert sorted(path.name for path in frames.iterdir()) == [
        "step-000000.png",
        "step-000001.png",
        "step-000002.png",
    ]
    with Image.open(tmp_path / "result.png") as image:
        assert image.size == (96, 64)
    output = tmp_path / "progress.gif"
    progress_gif.cli([str(frames), str(output)])
    with Image.open(output) as gif:
        assert gif.n_frames >= 2
        for index in range(gif.n_frames):
            gif.seek(index)
            assert gif.size == (96, 64)
            assert gif.convert("RGB").getpixel((95, 63)) != (0, 0, 0)


def test_vgg_feature_indices_and_shapes():
    model = vgg_model.models.vgg19(weights=None).features.eval()
    assert all(isinstance(model[index], nn.ReLU) for index in core.LAYERS)
    with torch.no_grad():
        features = core.get_features(torch.zeros(1, 3, 32, 48), model)
    assert [tuple(feature.shape) for feature in features.values()] == [
        (1, 64, 32, 48),
        (1, 128, 16, 24),
        (1, 256, 8, 12),
        (1, 512, 4, 6),
        (1, 512, 2, 3),
    ]


def test_gif_encoding_failure_preserves_destination(tmp_path, monkeypatch, capsys):
    Image.new("RGB", (16, 16)).save(tmp_path / "step-000000.png")
    output = tmp_path / "out.gif"
    output.write_bytes(b"previous GIF")

    def fail(_image, handle, **_):
        handle.write(b"partial encoding")
        raise OSError("encode failed")

    monkeypatch.setattr(Image.Image, "save", fail)
    with pytest.raises(SystemExit, match="2"):
        progress_gif.cli([str(tmp_path), str(output)])
    assert "encode failed" in capsys.readouterr().err
    assert output.read_bytes() == b"previous GIF"


def test_encoded_input_limit_precedes_decoder(tmp_path, monkeypatch):
    from stylecraft import images

    path = tmp_path / "input.webp"
    path.write_bytes(b"oversized")
    monkeypatch.setattr(images, "MAX_INPUT_BYTES", 8)
    monkeypatch.setattr(Image, "open", lambda *_, **__: pytest.fail("opened decoder"))
    with pytest.raises(ValueError, match="encoded bytes"):
        load_image(path)


@pytest.mark.parametrize("chunk", [b"VP8 ", b"VP8L", b"VP8X"])
def test_webp_pixel_limit_precedes_decoder(tmp_path, monkeypatch, chunk):
    from stylecraft import images

    path = tmp_path / "input.dat"
    image = Image.new("RGB", (32, 24), "red")
    if chunk == b"VP8X":
        image.save(
            path,
            format="WEBP",
            save_all=True,
            append_images=[Image.new("RGB", image.size, "blue")],
        )
    else:
        image.save(path, format="WEBP", lossless=chunk == b"VP8L")
    assert path.read_bytes()[12:16] == chunk
    assert load_image(path, size=24).shape[-2:] == (24, 32)
    monkeypatch.setattr(images, "MAX_INPUT_PIXELS", 767)
    monkeypatch.setattr(Image, "open", lambda *_, **__: pytest.fail("opened decoder"))
    with pytest.raises(ValueError, match="input exceeds 767 pixels"):
        load_image(path, size=24)


def test_cached_weights_are_checked_before_loading(monkeypatch, tmp_path):
    checkpoint = tmp_path / "checkpoints" / "vgg19-dcbb9e9d.pth"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"invalid checkpoint")
    monkeypatch.setattr(torch.hub, "get_dir", lambda: tmp_path)
    monkeypatch.setattr(
        torch, "load", lambda *_, **__: pytest.fail("loaded unchecked weights")
    )
    with pytest.raises(ValueError, match="checksum mismatch"):
        pipeline.load_model()


def test_legacy_load_rechecks_checkpoint_with_matching_stamp(monkeypatch, tmp_path):
    checkpoint = tmp_path / "checkpoints" / "vgg19-dcbb9e9d.pth"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"invalid checkpoint")
    info = checkpoint.stat()
    checkpoint.with_name(checkpoint.name + ".sha256ok").write_text(
        f"{info.st_size} {info.st_mtime_ns} {vgg_model.VGG19_SHA256}"
    )
    monkeypatch.setattr(torch.hub, "get_dir", lambda: tmp_path)

    def load(_handle, *, map_location, weights_only):
        assert weights_only, "loaded unchecked weights with unrestricted pickle"
        raise pickle.UnpicklingError("checkpoint that is not in the zipfile format")

    monkeypatch.setattr(torch, "load", load)
    with pytest.raises(ValueError, match="checksum mismatch"):
        pipeline.load_model()


@pytest.mark.parametrize(("extension", "width"), [("jpg", 65501), ("webp", 16384)])
def test_encoder_limits(job, monkeypatch, capsys, extension, width):
    job[2] = str(Path(job[2]).with_suffix(f".{extension}"))
    monkeypatch.setattr(
        pipeline, "load_image", lambda *_, **__: torch.zeros(1, 3, 16, width)
    )
    monkeypatch.setattr(pipeline, "load_model", lambda: pytest.fail("loaded model"))
    with pytest.raises(SystemExit, match="2"):
        cli.cli([*job, "--size", "32"])
    assert "output sides must be at most" in capsys.readouterr().err


def test_output_modes(tmp_path):
    output = tmp_path / "out.png"
    image = torch.zeros(1, 3, 2, 2)
    previous = os.umask(0o027)
    try:
        save_image(image, output)
    finally:
        os.umask(previous)
    assert stat.S_IMODE(output.stat().st_mode) == 0o640
    output.chmod(0o664)
    save_image(image, output)
    assert stat.S_IMODE(output.stat().st_mode) == 0o664


@pytest.mark.parametrize("optimizer", ["adam", "lbfgs"])
def test_divergence_is_reported(job, tmp_path, monkeypatch, capsys, optimizer):
    class NaN(nn.Module):
        def forward(self, image):
            return image * float("nan")

    model = nn.Sequential(NaN(), *(nn.Identity() for _ in range(29)))
    monkeypatch.setattr(pipeline, "load_model", lambda: model)
    with pytest.raises(SystemExit, match="2"):
        cli.cli(
            [
                *job,
                "--size",
                "32",
                "--steps",
                "1",
                "--save-every",
                "1",
                "--optimizer",
                optimizer,
            ]
        )
    assert "optimization diverged at step 1" in capsys.readouterr().err
    assert not (tmp_path / "result.png.frames").exists()
    assert not (tmp_path / "result.png").exists()


def failing_second_stage(error):
    calls = []

    def fake(content, *_, frames, **__):
        calls.append(1)
        (frames / f"step-{len(calls):06d}.png").touch()
        if len(calls) == 2:
            raise error
        return content

    return fake


def test_oom_in_later_stage_keeps_checkpoints(job, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pipeline, "load_model", tiny_model)
    monkeypatch.setattr(
        pipeline, "stylize", failing_second_stage(torch.OutOfMemoryError("OOM"))
    )
    args = [*job, "--size", "64", "--coarse-size", "32", "--save-every", "1"]
    with pytest.raises(SystemExit, match="2"):
        cli.cli(args)
    assert "out of memory. Reduce --size" in capsys.readouterr().err
    assert (tmp_path / "result.png.frames" / "step-000001.png").exists()


def test_oom_without_progress_removes_frames(job, tmp_path, monkeypatch, capsys):
    def fail(*_, **__):
        raise torch.OutOfMemoryError("simulated OOM")

    monkeypatch.setattr(pipeline, "load_model", tiny_model)
    monkeypatch.setattr(pipeline, "stylize", fail)
    with pytest.raises(SystemExit, match="2"):
        cli.cli([*job, "--size", "32", "--save-every", "1"])
    assert "Checkpoints saved" not in capsys.readouterr().err
    assert not (tmp_path / "result.png.frames").exists()


@pytest.mark.parametrize("stages", [[], ["--coarse-size", "32", "--size", "64"]])
def test_preserve_color_exports_content_chroma(job, tmp_path, monkeypatch, stages):
    style = tmp_path / "style.png"
    Image.new("RGB", (64, 64), (235, 220, 190)).save(style)
    job[1] = str(style)
    monkeypatch.setattr(pipeline, "load_model", tiny_model)
    cli.cli(
        [
            *job,
            "--size",
            "32",
            "--steps",
            "1",
            "--init",
            "noise",
            "--seed",
            "7",
            "--preserve-color",
            "--save-every",
            "1",
            *stages,
        ]
    )
    for output in (
        tmp_path / "result.png",
        tmp_path / "result.png.frames" / "step-000000.png",
    ):
        with Image.open(output) as image:
            assert image.getextrema()[0][0] < image.getextrema()[0][1]
            for red, green, blue in image.get_flattened_data():
                assert (green - red, blue - red) == pytest.approx((51, 102), abs=1)


def test_16bit_grayscale_png_preserves_midtones(tmp_path):
    path = tmp_path / "16bit.png"
    Image.new("I;16", (16, 16), 32768).save(path)
    result = tensor_to_image(load_image(path, size=16))
    assert result.getpixel((0, 0)) == pytest.approx((128, 128, 128), abs=1)


@pytest.mark.parametrize(("mode", "white"), [("I", 1000), ("F", 1.0), ("F", 10.0)])
def test_tiff_grayscale_preserves_midtones(tmp_path, mode, white):
    path = tmp_path / "grayscale.tiff"
    image = Image.new(mode, (16, 16), white)
    image.paste(white / 2 if mode == "F" else white // 2, (0, 0, 8, 16))
    image.save(path)
    result = tensor_to_image(load_image(path, size=16))
    assert result.getpixel((0, 0)) == pytest.approx((128, 128, 128), abs=1)
    assert result.getpixel((15, 15)) == pytest.approx((255, 255, 255), abs=1)


def test_gif_drops_checkpoint_metadata(tmp_path):
    from PIL.PngImagePlugin import PngInfo

    metadata = PngInfo()
    metadata.add_text("comment", "private checkpoint comment")
    for step, color in enumerate(("red", "blue")):
        Image.new("RGB", (16, 16), color).save(
            tmp_path / f"step-{step:06d}.png", pnginfo=metadata
        )
    output = tmp_path / "result.gif"
    progress_gif.cli([str(tmp_path), str(output)])
    with Image.open(output) as gif:
        assert gif.n_frames == 2
        for frame in range(gif.n_frames):
            gif.seek(frame)
            assert "comment" not in gif.info


def test_transfer_matches_cli(job, tmp_path, monkeypatch, capsys):
    from stylecraft import transfer

    monkeypatch.setattr(pipeline, "load_model", tiny_model)
    output = tmp_path / "api.png"
    assert (
        transfer(
            *job[:2],
            output,
            device="cpu",
            size=64,
            coarse_sizes=(32,),
            steps=1,
            preserve_color=True,
            save_every=2,
            optimizer_name="lbfgs",
        )
        == output
    )
    cli.cli(
        [
            *job,
            "--size",
            "64",
            "--coarse-size",
            "32",
            "--steps",
            "1",
            "--preserve-color",
            "--save-every",
            "2",
            "--optimizer",
            "lbfgs",
            "--lr",
            "1",
            "--quiet",
        ]
    )
    assert output.read_bytes() == Path(job[2]).read_bytes()
    frames = tmp_path / "api.png.frames"
    assert sorted(path.name for path in frames.iterdir()) == [
        "step-000000.png",
        "step-000001.png",
        "step-000002.png",
    ]
    assert capsys.readouterr().err == ""


def test_benchmark_emits_metrics(tmp_path, monkeypatch, capsys):
    import json
    import platform

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import compare

    monkeypatch.setattr(compare, "load_model", tiny_model)
    output = tmp_path / "benchmark.png"
    compare.main(["cpu", str(output)])
    report = json.loads(capsys.readouterr().out)
    assert report["device"] == "cpu"
    assert report["seconds"] >= 0
    if platform.system() == "Windows":
        assert report["peak_host_mib"] is None
    else:
        assert report["peak_host_mib"] > 0
    assert report["device_mib"] is None
    assert report["warmup_steps"] == 2
    assert report["steps"] == 50
    assert report["size"] == 192
    assert report["optimizer"] == "adam"
    assert report["threads"] == 4
    assert report["trial_seconds"] == [report["seconds"]]
    assert "stylecraft_version" in report and "commit" in report
    assert report["output"] == str(output)
    with Image.open(output) as image:
        assert min(image.size) == 192


def test_benchmark_reports_work_from_nested_and_moved_directories(
    tmp_path, monkeypatch, capsys
):
    import json

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import compare
    import report

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(compare, "load_model", tiny_model)
    monkeypatch.setattr(compare, "stylize", lambda content, *_, **__: content)
    run = Path("run")
    run.mkdir()
    compare.main(["cpu", "run/cpu.png"])
    redirected = run / "redirected.json"
    redirected.write_text(capsys.readouterr().out, encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        report.main([str(redirected)])
    assert "inside the submission directory" in capsys.readouterr().err
    report.main([str(redirected), "--allow-external-output"])
    assert '<td>1.0000<td><img src="run/cpu.png"' in capsys.readouterr().out

    compare.main(
        ["cpu", "run/cpu.png", "--report", "run/cpu.json", "--hardware", "Test CPU"]
    )
    metadata = json.loads((run / "cpu.json").read_text(encoding="utf-8"))
    assert metadata["output"] == "cpu.png"
    assert metadata["hardware"] == "Test CPU"
    run.rename("moved")
    report.main(["moved/cpu.json"])
    assert '<td>1.0000<td><img src="moved/cpu.png"' in capsys.readouterr().out


def test_benchmark_report_bounds_png_before_decode(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import report

    png = tmp_path / "result.png"
    Image.new("RGB", (1025, 1024)).save(png)
    monkeypatch.setattr(
        Image.Image, "convert", lambda *_, **__: pytest.fail("decoded PNG")
    )
    with pytest.raises(ValueError, match="exceeds 1,048,576 pixels"):
        report.read_luma(png)
    monkeypatch.setattr(report, "MAX_PNG_BYTES", png.stat().st_size - 1)
    monkeypatch.setattr(Image, "open", lambda *_, **__: pytest.fail("opened decoder"))
    with pytest.raises(ValueError, match="encoded bytes"):
        report.read_luma(png)


def test_benchmark_report_compares_outputs(tmp_path, monkeypatch, capsys):
    import json

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import report

    monkeypatch.chdir(tmp_path)
    for device, color in (("cpu", "black"), ("mps", "white")):
        output = f"{device} preview.png"
        Image.new("RGB", (16, 16), color).save(output)
        Path(f"{device}.json").write_text(
            json.dumps(
                {
                    "device": device,
                    "hardware": "<hardware>",
                    "platform": "test platform",
                    "torch": "2.10.0",
                    "seconds": 1.25,
                    "peak_host_mib": 123.5,
                    "output": output,
                }
            ),
            encoding="utf-8",
        )
    report.main(["cpu.json", "mps.json"])
    dashboard = capsys.readouterr().out
    assert '<td>1.0000<td><img src="cpu%20preview.png"' in dashboard
    assert '<td>0.0001<td><img src="mps%20preview.png"' in dashboard
    assert "&lt;hardware&gt;" in dashboard
    assert "<td>1.250<td>123.5" in dashboard


def test_backend_error_in_later_stage_keeps_checkpoints(
    job, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(pipeline, "load_model", tiny_model)
    monkeypatch.setattr(
        pipeline,
        "stylize",
        failing_second_stage(RuntimeError("CUDA error: simulated failure")),
    )
    args = [*job, "--size", "64", "--coarse-size", "32", "--save-every", "1"]
    with pytest.raises(SystemExit, match="2"):
        cli.cli(args)
    message = capsys.readouterr().err
    assert "cpu backend error: CUDA error: simulated failure" in message
    assert "Try --device cpu" not in message
    assert f"Checkpoints saved in {tmp_path / 'result.png.frames'}" in message
    assert (tmp_path / "result.png.frames" / "step-000001.png").exists()


def test_backend_error_without_progress_removes_frames(
    job, tmp_path, monkeypatch, capsys
):
    def fail(*_, **__):
        raise RuntimeError("MPS backend simulated failure")

    monkeypatch.setattr(pipeline, "load_model", tiny_model)
    monkeypatch.setattr(pipeline, "stylize", fail)
    with pytest.raises(SystemExit, match="2"):
        cli.cli([*job, "--size", "32", "--save-every", "1"])
    assert "cpu backend error: MPS backend simulated failure" in capsys.readouterr().err
    assert not (tmp_path / "result.png.frames").exists()


def test_decoder_error_keeps_its_message(job, monkeypatch, capsys):
    def fail(*_, **__):
        raise RuntimeError("decoder failure")

    monkeypatch.setattr(pipeline, "load_image", fail)
    with pytest.raises(SystemExit, match="2"):
        cli.cli(job)
    assert capsys.readouterr().err.endswith("error: decoder failure\n")


def test_stylize_validates_tensor_batch_and_checkpoint_interval(tmp_path):
    image = torch.zeros(1, 3, 8, 8)
    with pytest.raises(ValueError, match="batch size 1"):
        core.stylize(image, image.repeat(2, 1, 1, 1), None)
    with pytest.raises(ValueError, match="positive save_every"):
        core.stylize(image, image, None, frames=tmp_path)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"steps": 0}, "steps"),
        ({"lr": -1}, "lr"),
        ({"init": "other"}, "init"),
        ({"optimizer_name": "sgd"}, "optimizer_name"),
        ({"style_weight": float("inf")}, "loss weights"),
        ({"initial": torch.zeros(1, 3, 8, 9)}, "content tensor shape"),
    ],
)
def test_stylize_rejects_invalid_optimization_options(options, message):
    image = torch.zeros(1, 3, 8, 8)
    with pytest.raises(ValueError, match=message):
        core.stylize(image, image, None, **options)


def test_late_divergence_preserves_checkpoints(job, tmp_path, monkeypatch):
    def fail_second_stage(*args, **kwargs):
        if kwargs["step_offset"]:
            raise ValueError("optimization diverged")
        return core.stylize(*args, **kwargs)

    monkeypatch.setattr(pipeline, "load_model", tiny_model)
    monkeypatch.setattr(pipeline, "stylize", fail_second_stage)
    frames = tmp_path / "result.png.frames"
    with pytest.raises(ValueError, match="Checkpoints saved in") as error:
        pipeline.transfer(
            *job[:3], device="cpu", size=64, coarse_sizes=(32,), steps=1, save_every=1
        )
    assert str(frames) in str(error.value)
    assert (frames / "step-000001.png").is_file()
    assert not (tmp_path / "result.png").exists()


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_benchmark_times_only_synchronized_optimization(
    device, tmp_path, monkeypatch, capsys
):
    import json
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import compare

    events = []
    prepared = SimpleNamespace(to=lambda backend: prepared)
    for name in ("load_image", "load_model"):
        monkeypatch.setattr(
            compare, name, lambda *_, name=name, **__: events.append(name) or prepared
        )
    monkeypatch.setattr(compare, "resolve_device", lambda backend: backend)
    accelerator = getattr(compare.torch, device)
    monkeypatch.setattr(accelerator, "synchronize", lambda: events.append("sync"))
    memory_metric = "driver_allocated_memory"
    if device == "cuda":
        monkeypatch.setattr(accelerator, "get_device_name", lambda: "Test GPU")
        monkeypatch.setattr(
            accelerator, "reset_peak_memory_stats", lambda: events.append("reset")
        )
        memory_metric = "max_memory_allocated"
    monkeypatch.setattr(accelerator, memory_metric, lambda: 2**20)
    monkeypatch.setattr(
        compare, "stylize", lambda *_, steps, **__: events.append(steps)
    )
    monkeypatch.setattr(compare, "save_image", lambda *_: events.append("save"))
    stamps = iter((10, 13))
    monkeypatch.setattr(
        compare, "perf_counter", lambda: events.append("clock") or next(stamps)
    )

    compare.main([device, str(tmp_path / "run.png")])
    reset = ["reset"] if device == "cuda" else []
    assert events == [
        "load_image",
        "load_image",
        "load_model",
        2,
        "sync",
        *reset,
        "clock",
        50,
        "sync",
        "clock",
        "save",
    ]
    metadata = json.loads(capsys.readouterr().out)
    assert metadata["seconds"] == 3
    assert metadata["device_mib"] == 1


@pytest.fixture
def benchmark_submission(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import report

    run = tmp_path / "run"
    run.mkdir()
    Image.new("RGB", (16, 16)).save(run / "cpu.png")
    return (
        report,
        run / "cpu.json",
        {
            "device": "cpu",
            "hardware": "Test CPU",
            "platform": "test platform",
            "torch": "2.10.0",
            "seconds": 1.0,
            "peak_host_mib": None,
            "warmup_steps": 2,
            "steps": 50,
            "size": 192,
            "optimizer": "adam",
            "threads": 4,
            "commit": "a" * 40,
            "output": "cpu.png",
        },
    )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("device", 10, "nonempty string"),
        ("seconds", True, "finite non-negative"),
        ("seconds", float("nan"), "finite non-negative"),
        ("device_mib", float("inf"), "finite non-negative"),
        ("trial_seconds", [True], "finite non-negative"),
        ("trial_seconds", [2.0], "trial median"),
        ("peak_host_mib", -1, "finite non-negative"),
        ("output", "../outside.png", "inside the submission directory"),
        ("output", "missing.png", "regular PNG file"),
    ],
)
def test_benchmark_report_rejects_bad_fields(
    benchmark_submission, field, value, message, capsys
):
    import json

    report, path, metadata = benchmark_submission
    Image.new("RGB", (16, 16)).save(path.parent.parent / "outside.png")
    path.write_text(json.dumps(metadata | {field: value}), encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        report.main([str(path)])
    assert message in capsys.readouterr().err


def test_benchmark_report_rejects_oversize_json_before_parsing(
    benchmark_submission, monkeypatch
):
    report, path, _ = benchmark_submission
    path.write_bytes(b" " * (report.MAX_JSON_BYTES + 1))
    monkeypatch.setattr(
        report.json, "loads", lambda _: pytest.fail("parsed oversized JSON")
    )
    with pytest.raises(ValueError, match="encoded bytes"):
        report.read_run(path)


def test_benchmark_report_rejects_external_symlink(benchmark_submission):
    import json

    report, path, metadata = benchmark_submission
    outside = path.parent.parent / "outside.png"
    Image.new("RGB", (16, 16)).save(outside)
    link = path.parent / "link.png"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("runner cannot create symlinks")
    path.write_text(json.dumps(metadata | {"output": link.name}), encoding="utf-8")
    with pytest.raises(ValueError, match="inside the submission directory"):
        report.read_run(path)


def test_benchmark_registry_and_regression_comparison(
    benchmark_submission, monkeypatch, capsys
):
    import json

    report, path, metadata = benchmark_submission
    monkeypatch.chdir(path.parent.parent)
    report.main(["--registry", "."])
    assert "No submissions yet." in capsys.readouterr().out
    path.write_text(json.dumps(metadata), encoding="utf-8")
    Path("REFERENCE").write_text("run/cpu.json\n", encoding="utf-8")
    candidate = path.with_name("aaa-candidate.json")
    candidate.write_text(
        json.dumps(metadata | {"commit": "b" * 40, "seconds": 3.3}), encoding="utf-8"
    )
    path.write_text(json.dumps(metadata | {"seconds": 3.0}), encoding="utf-8")
    report.main(["--registry", "."])
    dashboard = capsys.readouterr().out
    assert "different or unknown StyleCraft revisions" in dashboard
    assert '<img src="run/cpu.png"' in dashboard
    assert dashboard.index("a" * 40) < dashboard.index("b" * 40)
    assert "50 adam steps at a 192 px short side" in dashboard
    assert "n/a" in dashboard
    report.main([str(path), str(candidate), "--check-regressions"])
    assert "≥10% slower" in capsys.readouterr().out
    candidate.write_text(
        json.dumps(
            metadata | {"commit": "b" * 40, "seconds": 3.3, "hardware": "Other CPU"}
        ),
        encoding="utf-8",
    )
    report.main([str(path), str(candidate), "--check-regressions"])
    assert "≥10% slower" not in capsys.readouterr().out
    candidate.write_text(
        json.dumps(metadata | {"commit": "b" * 40, "seconds": 3.3, "steps": 60}),
        encoding="utf-8",
    )
    report.main([str(path), str(candidate), "--check-regressions"])
    assert "≥10% slower" not in capsys.readouterr().out


@pytest.mark.parametrize("animated", [False, True])
def test_benchmark_report_rejects_nonopaque_or_animated_png(
    benchmark_submission, animated
):
    report, path, _ = benchmark_submission
    png = path.with_suffix(".png")
    if animated:
        Image.new("RGB", (16, 16)).save(
            png, save_all=True, append_images=[Image.new("RGB", (16, 16), "white")]
        )
    else:
        Image.new("RGBA", (16, 16)).save(png)
    with pytest.raises(ValueError, match="opaque, still PNG"):
        report.read_luma(png)


@pytest.mark.parametrize("value", [256, 65535])
def test_benchmark_report_rejects_16_bit_png(benchmark_submission, value):
    report, path, _ = benchmark_submission
    png = path.with_suffix(".png")
    Image.new("I;16", (16, 16), value).save(png)
    with pytest.raises(ValueError, match="16-bit PNGs are unsupported"):
        report.read_luma(png)


def test_benchmark_artifact_contains_only_validated_previews(benchmark_submission):
    import json

    report, path, metadata = benchmark_submission
    root = path.parent.parent
    (root / "REFERENCE").write_text("run/cpu.json\n", encoding="utf-8")
    path.write_text(json.dumps(metadata), encoding="utf-8")
    (path.parent / "ignored.png").write_bytes(b"unvalidated")
    artifact = root / "artifact"
    report.main(["--registry", str(root), "--artifact-dir", str(artifact)])
    assert sorted(p.name for p in artifact.iterdir()) == [
        "benchmark.html",
        "preview-1.png",
    ]
    preview = artifact / "preview-1.png"
    assert not preview.is_symlink()
    assert preview.read_bytes() == path.with_suffix(".png").read_bytes()
    assert 'src="preview-1.png"' in (artifact / "benchmark.html").read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize("problem", ["missing reference", "shape mismatch", "symlink"])
def test_benchmark_registry_rejects_invalid_artifact_input(
    benchmark_submission, problem, capsys
):
    import json

    report, path, metadata = benchmark_submission
    root = path.parent.parent
    path.write_text(json.dumps(metadata), encoding="utf-8")
    if problem != "missing reference":
        (root / "REFERENCE").write_text("run/cpu.json\n", encoding="utf-8")
        candidate = path.with_name("candidate.png")
        if problem == "shape mismatch":
            Image.new("RGB", (16, 32)).save(candidate)
        else:
            try:
                candidate.symlink_to(path.with_suffix(".png"))
            except OSError:
                pytest.skip("runner cannot create symlinks")
        candidate.with_suffix(".json").write_text(
            json.dumps(metadata | {"output": candidate.name}), encoding="utf-8"
        )
    artifact = root / "artifact"
    with pytest.raises(SystemExit, match="2"):
        report.main(["--registry", str(root), "--artifact-dir", str(artifact)])
    message = {
        "missing reference": "REFERENCE must name",
        "shape mismatch": "SSIM requires matching images",
        "symlink": "output cannot be a symlink",
    }[problem]
    assert message in capsys.readouterr().err
    assert not artifact.exists()


def test_benchmark_repeated_trials_report_median_and_interval(
    benchmark_submission, monkeypatch, capsys
):
    import json

    import compare

    report, path, _ = benchmark_submission
    samples = [6, 1, 3, 2, 5, 4]
    stamps = iter(stamp for sample in samples for stamp in (10, 10 + sample))
    monkeypatch.setattr(compare, "perf_counter", lambda: next(stamps))
    monkeypatch.setattr(compare, "load_model", tiny_model)
    monkeypatch.setattr(compare, "stylize", lambda content, *_, **__: content)
    compare.main(
        ["cpu", str(path.with_suffix(".png")), "--report", str(path), "--trials", "6"]
    )
    run = json.loads(path.read_text(encoding="utf-8"))
    assert run["trial_seconds"] == samples
    assert run["seconds"] == 3.5
    report.main([str(path)])
    assert "3.500<br>6 trials<br>≥95% CI [1.000, 6.000]" in capsys.readouterr().out


def test_seeded_noise_uses_cpu_generator(monkeypatch):
    devices = []
    real = torch.Generator

    def spy(device="cpu"):
        devices.append(str(device))
        return real(device)

    monkeypatch.setattr(core.torch, "Generator", spy)
    content = torch.zeros(1, 3, 8, 8)
    runs = [
        core.stylize(
            content,
            content,
            tiny_model(),
            steps=1,
            init="noise",
            seed=7,
            progress=False,
        )
        for _ in range(2)
    ]
    torch.testing.assert_close(runs[0], runs[1])
    assert devices == ["cpu", "cpu"]


def test_valid_checksum_is_stamped_and_not_rehashed(monkeypatch, tmp_path):
    checkpoint = tmp_path / "checkpoints" / "vgg19-dcbb9e9d.pth"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"weights")
    monkeypatch.setattr(torch.hub, "get_dir", lambda: tmp_path)
    monkeypatch.setattr(
        vgg_model, "VGG19_SHA256", hashlib.sha256(b"weights").hexdigest()
    )
    state = vgg_model.models.vgg19(weights=None, init_weights=False).state_dict()
    loaded = []
    monkeypatch.setattr(torch, "load", lambda *_, **__: loaded.append(1) or state)
    stamp = checkpoint.with_name(checkpoint.name + ".sha256ok")
    calls = []
    real = hashlib.sha256
    monkeypatch.setattr(vgg_model.hashlib, "sha256", lambda: calls.append(1) or real())
    vgg_model.load_model()
    assert calls and stamp.exists()
    calls.clear()
    vgg_model.load_model()
    assert not calls
    assert len(loaded) == 2


@pytest.mark.parametrize(
    "options",
    [{"seed": -1}, {"seed": 2**64}, {"seed": True}, {"steps": True}],
)
def test_validate_optimization_rejects_bad_integers(options):
    kwargs = {"steps": 1, "lr": None, "init": "noise", "optimizer_name": "adam"}
    kwargs.update(options)
    with pytest.raises(ValueError):
        core.validate_optimization(
            kwargs["steps"], None, "noise", "adam", (1, 1, 0), kwargs.get("seed")
        )


def test_transfer_rejects_float_size(job):
    with pytest.raises(ValueError, match="--size"):
        pipeline.transfer(job[0], job[1], job[2], size=512.0, device="cpu")


def test_non_device_runtime_error_is_not_labelled_backend(
    job, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(pipeline, "load_model", tiny_model)
    monkeypatch.setattr(
        pipeline, "stylize", failing_second_stage(RuntimeError("shape mismatch"))
    )
    args = [*job, "--size", "64", "--coarse-size", "32", "--save-every", "1"]
    with pytest.raises(SystemExit, match="2"):
        cli.cli(args)
    message = capsys.readouterr().err
    assert "shape mismatch" in message and "backend error" not in message
    assert f"Checkpoints saved in {tmp_path / 'result.png.frames'}" in message


def test_inf_loss_on_line_search_trial_point_is_not_divergence():
    class InfOnce(nn.Module):
        calls = 0

        def forward(self, image):
            InfOnce.calls += 1
            out = image * 1.0
            if InfOnce.calls == 4:  # first line-search trial after the reference passes
                out = out.abs() * 1e30  # squares overflow to inf, not NaN
            return out

    model = nn.Sequential(InfOnce(), *(nn.Identity() for _ in range(29)))
    content = torch.rand(1, 3, 8, 8)
    style = torch.rand(1, 3, 8, 8)
    result = core.stylize(
        content, style, model, steps=2, optimizer_name="lbfgs", progress=False
    )
    assert torch.isfinite(result).all()


def test_save_failure_writes_recovery_png(job, tmp_path, monkeypatch, capsys):
    real_save = pipeline.save_image

    def flaky(image, path):
        if Path(path).name == "result.png":
            raise OSError("disk full")
        return real_save(image, path)

    monkeypatch.setattr(pipeline, "load_model", tiny_model)
    monkeypatch.setattr(pipeline, "save_image", flaky)
    with pytest.raises(SystemExit, match="2"):
        cli.cli([*job, "--size", "32", "--steps", "1"])
    recovered = tmp_path / "result.recovered.png"
    assert f"Result saved to {recovered}" in capsys.readouterr().err
    assert recovered.is_file() and not (tmp_path / "result.png").exists()


@pytest.mark.parametrize(
    "options", [{"save_every": 2.5}, {"coarse_sizes": (32.0,), "size": 64}]
)
def test_transfer_rejects_non_integer_intervals_and_sizes(job, options):
    with pytest.raises(ValueError, match="integer"):
        pipeline.transfer(*job[:3], device="cpu", **options)


def test_mps_oom_runtime_error_gets_reduce_size_hint(job, monkeypatch, capsys):
    def fail(*_, **__):
        raise RuntimeError("MPS backend out of memory (MPS allocated: 8 GiB)")

    monkeypatch.setattr(pipeline, "load_model", tiny_model)
    monkeypatch.setattr(pipeline, "stylize", fail)
    with pytest.raises(SystemExit, match="2"):
        cli.cli([*job, "--size", "32"])
    assert "out of memory. Reduce --size" in capsys.readouterr().err


def test_regression_check_ignores_reference_without_protocol_fields(
    benchmark_submission, monkeypatch, capsys
):
    import json

    report, path, metadata = benchmark_submission
    monkeypatch.chdir(path.parent.parent)
    bare = {k: v for k, v in metadata.items() if k not in report.PROTOCOL_FIELDS}
    path.write_text(json.dumps(bare), encoding="utf-8")
    candidate = path.with_name("aaa-candidate.json")
    candidate.write_text(
        json.dumps(metadata | {"commit": "b" * 40, "seconds": 9.0}), encoding="utf-8"
    )
    report.main([str(path), str(candidate), "--check-regressions"])
    assert "≥10% slower" not in capsys.readouterr().out
