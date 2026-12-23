import argparse
import math
from pathlib import Path

import torch
from PIL import Image
from torchvision import models
from tqdm import tqdm

from utils import NORMALIZE, OUTPUT_FORMATS, load_image, normalization_stats, save_image

# Use the ReLU output after the first convolution in each VGG block.
LAYERS = {1: "conv1_1", 6: "conv2_1", 11: "conv3_1", 20: "conv4_1", 29: "conv5_1"}
STYLE_WEIGHTS = dict(zip(LAYERS.values(), (1.0, 0.75, 0.2, 0.2, 0.2)))


def get_features(image, model):
    features = {}
    for index, layer in enumerate(model):
        image = layer(image)
        if index in LAYERS:
            features[LAYERS[index]] = image
        if index == max(LAYERS):
            break
    return features


def gram_matrix(tensor):
    _, channels, height, width = tensor.shape
    flat = tensor.reshape(channels, height * width)
    return (flat @ flat.T) / (channels * height * width)


def stylize(
    content,
    style,
    model,
    *,
    steps=300,
    lr=0.02,
    content_weight=1.0,
    style_weight=1e6,
    init="content",
    seed=None,
    save_every=None,
    frames=None,
    initial=None,
    optimizer_name="adam",
    tv_weight=0.0,
    step_offset=0,
):
    model.eval().requires_grad_(False)
    with torch.no_grad():
        content_reference = get_features(content, model)["conv4_1"]
        style_reference = {
            layer: gram_matrix(feature)
            for layer, feature in get_features(style, model).items()
        }

    target = content.detach().clone()
    if initial is not None:
        target = initial.detach().clone()
    elif init == "noise":
        if seed is not None:
            # MPS has no per-run generator, so generate seeded noise on CPU.
            noise_device = "cpu" if target.device.type == "mps" else target.device
            generator = torch.Generator(device=noise_device).manual_seed(seed)
            target = torch.rand(
                target.shape, device=noise_device, generator=generator
            ).to(target)
        else:
            target.uniform_()
        target = NORMALIZE(target)
    target.requires_grad_(True)
    mean, std = normalization_stats(target)
    minimum, maximum = -mean / std, (1 - mean) / std
    if optimizer_name == "lbfgs":
        optimizer = torch.optim.LBFGS(
            [target],
            lr=lr,
            max_iter=1,
            history_size=10,
            line_search_fn="strong_wolfe",
        )
    else:
        optimizer = torch.optim.Adam([target], lr=lr)

    if frames is not None and step_offset == 0:
        save_image(target, frames / "step-000000.png")

    def closure():
        optimizer.zero_grad()
        features = get_features(target, model)
        content_loss = (features["conv4_1"] - content_reference).square().mean()
        style_loss = sum(
            weight
            * (gram_matrix(features[layer]) - style_reference[layer]).square().mean()
            for layer, weight in STYLE_WEIGHTS.items()
        )
        loss = content_weight * content_loss + style_weight * style_loss
        if tv_weight:
            rgb = target * std
            loss = loss + tv_weight * (
                rgb.diff(dim=-1).abs().mean() + rgb.diff(dim=-2).abs().mean()
            )
        loss.backward()
        return loss

    for step in tqdm(range(1, steps + 1)):
        optimizer.step(closure)
        with torch.no_grad():
            target.clamp_(minimum, maximum)
        checkpoint = step_offset + step
        if frames is not None and (checkpoint % save_every == 0 or step == steps):
            save_image(target, frames / f"step-{checkpoint:06d}.png")
    return target.detach()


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
        style = load_image(args.style_image_path, int(style_size), min_side=64)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        parser.error(str(error))

    try:
        model = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
    except (OSError, RuntimeError) as error:
        parser.error(f"could not load VGG-19 weights: {error}")
    for index, layer in enumerate(model):
        if isinstance(layer, torch.nn.MaxPool2d):
            model[index] = torch.nn.AvgPool2d(kernel_size=2, stride=2)

    model, content, style = model.to(device), content.to(device), style.to(device)
    if frames is not None:
        try:
            frames.mkdir()
        except OSError as error:
            parser.error(str(error))
    target = None
    try:
        for stage, size in enumerate(sizes):
            content_stage = resize_short_side(content, size)
            style_stage = resize_short_side(style, int(size * args.style_scale))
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
            )
        save_image(target, output)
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


if __name__ == "__main__":
    cli()
