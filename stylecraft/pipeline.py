import math
import re
from pathlib import Path

import torch

from .core import stylize, validate_optimization
from .images import OUTPUT_FORMATS, load_image, save_image, validate_output_size
from .model import load_model, resolve_device

# Messages from GPU backends (OOM is handled separately); anything else is not a device fault.
_DEVICE_ERROR = re.compile(r"\b(cuda|cudnn|cublas|mps|hip|xpu|nccl)\b", re.IGNORECASE)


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


def _cleanup_frames(frames):
    """Remove the checkpoint directory if it holds no progress; return True if kept."""
    if frames is None or not frames.is_dir():
        return False
    try:
        files = list(frames.iterdir())
        initial_frame = frames / "step-000000.png"
        if files and files != [initial_frame]:
            return True
        initial_frame.unlink(missing_ok=True)
        frames.rmdir()
    except OSError:
        return frames.is_dir()
    return False


def _kept_note(frames):
    return f" Checkpoints saved in {frames}." if frames and frames.is_dir() else ""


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
    validate_optimization(
        steps,
        lr,
        init,
        optimizer_name,
        (content_weight, style_weight, tv_weight),
        seed,
    )
    if save_every is not None and (type(save_every) is not int or save_every < 1):
        raise ValueError("--save-every must be a positive integer")
    if (
        type(size) is not int
        or not 16 <= size <= 1024
        or not math.isfinite(style_scale)
    ):
        raise ValueError("--size must be 16–1024 and --style-scale must be finite")
    if any(type(s) is not int for s in coarse_sizes):
        raise ValueError("--coarse-size values must be integers")
    sizes = [*coarse_sizes, size]
    if min(sizes) < 16 or sizes != sorted(set(sizes)):
        raise ValueError(
            "--coarse-size values must be at least 16 and strictly increase up to --size"
        )
    style_size = size * style_scale
    if not 16 <= sizes[0] * style_scale or style_size > 1024:
        raise ValueError("--size times --style-scale must be 16–1024")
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
    content = load_image(content_path, size)
    validate_output_size(content.shape[-2:], OUTPUT_FORMATS[output.suffix.lower()])
    style = load_image(style_path, int(style_size), min_side=64)
    try:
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
        except BaseException as error:
            kept = _cleanup_frames(frames)
            if isinstance(error, ValueError) and kept:
                raise ValueError(f"{error} Checkpoints saved in {frames}.") from error
            raise
    except RuntimeError as error:
        # MPS reports OOM as a plain RuntimeError, CUDA/CPU as torch.OutOfMemoryError.
        if (
            isinstance(error, torch.OutOfMemoryError)
            or "out of memory" in str(error).lower()
        ):
            hint = (
                "Reduce --size."
                if device == "cpu"
                else "Reduce --size or try --device cpu."
            )
            raise RuntimeError(f"out of memory. {hint}{_kept_note(frames)}") from error
        if not _DEVICE_ERROR.search(str(error)):
            if note := _kept_note(frames):
                raise RuntimeError(f"{error}.{note}") from error
            raise
        hint = "" if device == "cpu" else " Try --device cpu."
        raise RuntimeError(
            f"{device} backend error: {error}.{hint}{_kept_note(frames)}"
        ) from error
    try:
        save_image(target, output)
    except OSError as error:
        directory = frames if frames is not None and frames.is_dir() else output.parent
        fallback = directory / f"{output.stem}.recovered.png"
        try:
            save_image(target, fallback)
        except (OSError, ValueError) as fallback_error:
            raise OSError(
                f"could not save {output} ({error}) or {fallback} ({fallback_error})"
            ) from error
        raise OSError(
            f"could not save {output} ({error}). Result saved to {fallback}."
        ) from error
    return output
