import argparse
import hashlib
import math
import shutil
from pathlib import Path

import torch
from PIL import Image
from torchvision import models

from .core import stylize
from .images import OUTPUT_FORMATS, load_image, save_image, validate_output_size

VGG19_SHA256 = "dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44"


def load_model():
    url = models.VGG19_Weights.IMAGENET1K_V1.url
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / url.rsplit("/", 1)[-1]
    if not checkpoint.exists():
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(url, str(checkpoint), hash_prefix=VGG19_SHA256)
    with checkpoint.open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != VGG19_SHA256:
            raise ValueError(
                f"VGG-19 checksum mismatch. Remove {checkpoint} and retry."
            )
        handle.seek(0)
        state = torch.load(handle, map_location="cpu", weights_only=True)

    model = models.vgg19(weights=None, init_weights=False).features
    model.load_state_dict(
        {
            key.removeprefix("features."): value
            for key, value in state.items()
            if key.startswith("features.")
        }
    )
    for index, layer in enumerate(model):
        if isinstance(layer, torch.nn.MaxPool2d):
            model[index] = torch.nn.AvgPool2d(kernel_size=2, stride=2)
    return model


def resolve_device(requested):
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if requested == "auto":
        return next(device for device, enabled in available.items() if enabled)
    if not available[requested]:
        raise ValueError(f"requested device is unavailable: {requested}")
    return requested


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

    if args.steps < 1 or (args.save_every is not None and args.save_every < 1):
        parser.error("--steps and --save-every must be positive")
    if not 16 <= args.size <= 1024 or not math.isfinite(args.style_scale):
        parser.error("--size must be 16–1024 and --style-scale must be finite")
    sizes = [*args.coarse_size, args.size]
    if min(sizes) < 16 or sizes != sorted(set(sizes)):
        parser.error(
            "--coarse-size values must be at least 16 and strictly increase up to --size"
        )
    style_size = args.size * args.style_scale
    if not 16 <= sizes[0] * args.style_scale or style_size > 1024:
        parser.error("--size times --style-scale must be 16–1024")
    lr = (
        args.lr if args.lr is not None else (1.0 if args.optimizer == "lbfgs" else 0.02)
    )
    if not math.isfinite(lr) or lr <= 0:
        parser.error("--lr must be finite and positive")
    if any(
        not math.isfinite(weight) or weight < 0
        for weight in (args.content_weight, args.style_weight, args.tv_weight)
    ):
        parser.error("loss weights must be finite and non-negative")
    if args.seed is not None and not 0 <= args.seed < 2**64:
        parser.error("--seed must be between 0 and 2**64 - 1")
    if args.seed is not None and args.init != "noise":
        parser.error("--seed requires --init noise")

    output = args.output_path
    for path in (args.content_image_path, args.style_image_path):
        if not path.is_file():
            parser.error(f"input image does not exist: {path}")
        if path.resolve() == output.resolve() or (
            output.is_file() and output.samefile(path)
        ):
            parser.error(f"output would overwrite input image: {path}")
    if not output.parent.is_dir() or output.is_dir():
        parser.error(f"output must be a file in an existing directory: {output}")
    if output.suffix.lower() not in OUTPUT_FORMATS:
        parser.error(f"unsupported output extension: {output.suffix or '(none)'}")

    frames = None
    if args.save_every is not None:
        frames = output.with_suffix(output.suffix + ".frames")
        if frames.exists():
            parser.error(f"checkpoint directory already exists: {frames}")

    try:
        device = resolve_device(args.device)
        content = load_image(args.content_image_path, args.size)
        validate_output_size(content.shape[-2:], OUTPUT_FORMATS[output.suffix.lower()])
        style = load_image(args.style_image_path, int(style_size), min_side=64)
    except torch.OutOfMemoryError:
        parser.error("out of memory. Reduce --size or try --device cpu.")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        parser.error(str(error))

    try:
        try:
            model = load_model()
        except torch.OutOfMemoryError:
            raise
        except (OSError, ValueError, RuntimeError) as error:
            parser.error(f"could not load VGG-19 weights: {error}")
        model = model.to(device)
        if frames is not None:
            frames.mkdir()
    except torch.OutOfMemoryError:
        parser.error("out of memory. Reduce --size or try --device cpu.")
    except OSError as error:
        parser.error(str(error))
    target = None
    try:
        for stage, size in enumerate(sizes):
            content_stage = resize_short_side(content, size).to(device)
            style_stage = resize_short_side(style, int(size * args.style_scale)).to(
                device
            )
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
                steps=args.steps,
                lr=lr,
                content_weight=args.content_weight,
                style_weight=args.style_weight,
                init=args.init,
                seed=args.seed,
                save_every=args.save_every,
                frames=frames,
                initial=target,
                optimizer_name=args.optimizer,
                tv_weight=args.tv_weight,
                step_offset=stage * args.steps,
                preserve_color=args.preserve_color,
            )
        save_image(target, output)
    except (torch.OutOfMemoryError, ValueError) as error:
        if frames is not None:
            shutil.rmtree(frames, ignore_errors=True)
        if isinstance(error, torch.OutOfMemoryError):
            parser.error("out of memory. Reduce --size or try --device cpu.")
        parser.error(str(error))
    except OSError as error:
        parser.error(str(error))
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
