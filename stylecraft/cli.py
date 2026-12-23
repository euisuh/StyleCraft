import argparse
import math
import shutil
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
from PIL import Image

from .core import stylize
from .images import OUTPUT_FORMATS, load_image, save_image, validate_output_size
from .model import load_model, resolve_device


def resize_short_side(tensor, size):
    height, width = tensor.shape[-2:]
    short = min(height, width)
    if size == short:
        return tensor
    return torch.nn.functional.interpolate(
        tensor,
        size=(height * size // short, width * size // short),
        mode="bilinear",
        align_corners=False,
        antialias=size < short,
    )


def cli(argv=None):
    parser = argparse.ArgumentParser(description="Neural Style Transfer with PyTorch")
    try:
        installed_version = version("stylecraft")
    except PackageNotFoundError:
        installed_version = "uninstalled"
    parser.add_argument("--version", action="version", version=installed_version)
    parser.add_argument(
        "--quiet", action="store_true", help="Hide optimization progress"
    )
    parser.add_argument("content_image_path", type=Path)
    parser.add_argument("style_image_path", type=Path)
    parser.add_argument("output_path", type=Path)
    parser.add_argument("--steps", "--iters", type=int, default=300)
    parser.add_argument(
        "--lr", type=float, help="Learning rate (default: Adam 0.02, L-BFGS 1.0)"
    )
    parser.add_argument("--content-weight", type=float, default=1.0)
    parser.add_argument("--style-weight", type=float, default=1e6)
    parser.add_argument(
        "--size", type=int, default=512, help="Content short side in pixels"
    )
    parser.add_argument(
        "--style-scale",
        type=float,
        default=0.5,
        help="Style short side relative to --size",
    )
    parser.add_argument("--init", choices=("content", "noise"), default="content")
    parser.add_argument("--seed", type=int, help="Seed for noise initialization")
    parser.add_argument(
        "--device", choices=("auto", "cuda", "mps", "cpu"), default="auto"
    )
    parser.add_argument(
        "--coarse-size",
        type=int,
        action="append",
        default=[],
        help="Optimize at this short side before --size; repeat in ascending order",
    )
    parser.add_argument("--optimizer", choices=("adam", "lbfgs"), default="adam")
    parser.add_argument(
        "--tv-weight",
        type=float,
        default=0.0,
        help="Total-variation weight for smoothing",
    )
    parser.add_argument(
        "--save-every", type=int, metavar="N", help="Save PNG checkpoints every N steps"
    )
    parser.add_argument(
        "--preserve-color",
        action="store_true",
        help="Transfer luminance and retain content colors",
    )
    args = parser.parse_args(argv)

    try:
        transfer(
            args.content_image_path,
            args.style_image_path,
            args.output_path,
            steps=args.steps,
            lr=args.lr,
            content_weight=args.content_weight,
            style_weight=args.style_weight,
            size=args.size,
            style_scale=args.style_scale,
            init=args.init,
            seed=args.seed,
            device=args.device,
            coarse_sizes=args.coarse_size,
            optimizer_name=args.optimizer,
            tv_weight=args.tv_weight,
            save_every=args.save_every,
            preserve_color=args.preserve_color,
            progress=not args.quiet,
        )
    except (OSError, ValueError, RuntimeError, Image.DecompressionBombError) as error:
        parser.error(str(error))


def transfer(
    content_path,
    style_path,
    output_path,
    *,
    steps=300,
    lr=None,
    content_weight=1.0,
    style_weight=1e6,
    size=512,
    style_scale=0.5,
    init="content",
    seed=None,
    device="auto",
    coarse_sizes=(),
    optimizer_name="adam",
    tv_weight=0.0,
    save_every=None,
    preserve_color=False,
    progress=False,
):
    """Stylize two image files and return the path to the saved result."""
    if init not in ("content", "noise"):
        raise ValueError("init must be content or noise")
    if optimizer_name not in ("adam", "lbfgs"):
        raise ValueError("optimizer_name must be adam or lbfgs")
    if steps < 1 or (save_every is not None and save_every < 1):
        raise ValueError("--steps and --save-every must be positive")
    if not 16 <= size <= 1024 or not math.isfinite(style_scale):
        raise ValueError("--size must be 16–1024 and --style-scale must be finite")
    sizes = [*coarse_sizes, size]
    if min(sizes) < 16 or sizes != sorted(set(sizes)):
        raise ValueError(
            "--coarse-size values must be at least 16 and strictly increase up to --size"
        )
    style_size = size * style_scale
    if not 16 <= sizes[0] * style_scale or style_size > 1024:
        raise ValueError("--size times --style-scale must be 16–1024")
    if lr is not None and not 0 < lr <= torch.finfo(torch.float32).max:
        raise ValueError("--lr must be finite, positive, and fit in float32")
    if any(
        not math.isfinite(weight) or weight < 0
        for weight in (content_weight, style_weight, tv_weight)
    ):
        raise ValueError("loss weights must be finite and non-negative")
    if seed is not None and not 0 <= seed < 2**64:
        raise ValueError("--seed must be between 0 and 2**64 - 1")
    if seed is not None and init != "noise":
        raise ValueError("--seed requires --init noise")

    output = Path(output_path)
    content_path, style_path = Path(content_path), Path(style_path)
    for path in (content_path, style_path):
        if not path.is_file():
            raise ValueError(f"input image does not exist: {path}")
        if path.resolve() == output.resolve() or (
            output.is_file() and output.samefile(path)
        ):
            raise ValueError(f"output would overwrite input image: {path}")
    if not output.parent.is_dir() or output.is_dir():
        raise ValueError(f"output must be a file in an existing directory: {output}")
    if output.suffix.lower() not in OUTPUT_FORMATS:
        raise ValueError(f"unsupported output extension: {output.suffix or '(none)'}")

    frames = None
    if save_every is not None:
        frames = output.with_suffix(output.suffix + ".frames")
        if frames.exists():
            raise ValueError(f"checkpoint directory already exists: {frames}")

    device = resolve_device(device)
    try:
        content = load_image(content_path, size)
        validate_output_size(content.shape[-2:], OUTPUT_FORMATS[output.suffix.lower()])
        style = load_image(style_path, int(style_size), min_side=64)
        try:
            model = load_model()
        except torch.OutOfMemoryError:
            raise
        except (OSError, ValueError, RuntimeError) as error:
            raise ValueError(f"could not load VGG-19 weights: {error}") from error
        model = model.to(device)
        if frames is not None:
            frames.mkdir()
        target = None
        try:
            for stage, stage_size in enumerate(sizes):
                content_stage = resize_short_side(content, stage_size).to(device)
                style_stage = resize_short_side(
                    style, int(stage_size * style_scale)
                ).to(device)
                if target is not None:
                    target = torch.nn.functional.interpolate(
                        target,
                        size=content_stage.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                target = stylize(
                    content_stage,
                    style_stage,
                    model,
                    steps=steps,
                    lr=lr,
                    content_weight=content_weight,
                    style_weight=style_weight,
                    init=init,
                    seed=seed,
                    save_every=save_every,
                    frames=frames,
                    initial=target,
                    optimizer_name=optimizer_name,
                    tv_weight=tv_weight,
                    step_offset=stage * steps,
                    preserve_color=preserve_color,
                    progress=progress,
                )
            save_image(target, output)
        except (RuntimeError, ValueError):
            if frames is not None:
                shutil.rmtree(frames, ignore_errors=True)
            raise
        except OSError:
            raise
        except BaseException:
            if frames is not None:
                try:
                    files = list(frames.iterdir())
                    initial_frame = frames / "step-000000.png"
                    if not files or files == [initial_frame]:
                        initial_frame.unlink(missing_ok=True)
                        frames.rmdir()
                except OSError:
                    pass
            raise
    except torch.OutOfMemoryError as error:
        raise RuntimeError(
            "out of memory. Reduce --size or try --device cpu."
        ) from error
    except RuntimeError as error:
        raise RuntimeError(
            f"{device} backend error: {error}. Try --device cpu."
        ) from error
    return output
