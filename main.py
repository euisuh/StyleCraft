import argparse
import math
from pathlib import Path

import torch
from PIL import Image
from torchvision import models
from tqdm import tqdm

from utils import NORMALIZE, load_image, normalization_stats, save_image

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
    content, style, model, *, steps=300, lr=0.02, content_weight=1.0,
    style_weight=1e6, init="content", seed=None, save_every=None, frames=None,
):
    model.eval().requires_grad_(False)
    with torch.no_grad():
        content_reference = get_features(content, model)["conv4_1"]
        style_reference = {
            layer: gram_matrix(feature) for layer, feature in get_features(style, model).items()
        }

    target = content.detach().clone()
    if init == "noise":
        generator = None if seed is None else torch.Generator(device=target.device).manual_seed(seed)
        target = NORMALIZE(target.uniform_(generator=generator))
    target.requires_grad_(True)
    mean, std = normalization_stats(target)
    minimum, maximum = -mean / std, (1 - mean) / std
    optimizer = torch.optim.Adam([target], lr=lr)

    if frames is not None:
        save_image(target, frames / "step-000000.png")

    for step in tqdm(range(1, steps + 1)):
        optimizer.zero_grad()
        features = get_features(target, model)
        content_loss = (features["conv4_1"] - content_reference).square().mean()
        style_loss = sum(
            weight * (gram_matrix(features[layer]) - style_reference[layer]).square().mean()
            for layer, weight in STYLE_WEIGHTS.items()
        )
        (content_weight * content_loss + style_weight * style_loss).backward()
        optimizer.step()
        with torch.no_grad():
            target.clamp_(minimum, maximum)
        if frames is not None and (step % save_every == 0 or step == steps):
            save_image(target, frames / f"step-{step:06d}.png")
    return target.detach()


def cli(argv=None):
    parser = argparse.ArgumentParser(description="Neural Style Transfer with PyTorch")
    parser.add_argument("content_image_path", type=Path)
    parser.add_argument("style_image_path", type=Path)
    parser.add_argument("output_path", type=Path)
    parser.add_argument("--steps", "--iters", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--content-weight", type=float, default=1.0)
    parser.add_argument("--style-weight", type=float, default=1e6)
    parser.add_argument("--size", type=int, default=512, help="Content short side in pixels")
    parser.add_argument("--style-scale", type=float, default=0.5, help="Style short side relative to --size")
    parser.add_argument("--init", choices=("content", "noise"), default="content")
    parser.add_argument("--seed", type=int, help="Seed for noise initialization")
    parser.add_argument("--save-every", type=int, metavar="N", help="Save PNG checkpoints every N steps")
    args = parser.parse_args(argv)

    if args.steps < 1 or (args.save_every is not None and args.save_every < 1):
        parser.error("--steps and --save-every must be positive")
    if not 16 <= args.size <= 1024 or not math.isfinite(args.style_scale):
        parser.error("--size must be 16–1024 and --style-scale must be finite")
    style_size = args.size * args.style_scale
    if not 16 <= style_size <= 1024:
        parser.error("--size times --style-scale must be 16–1024")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    if any(not math.isfinite(weight) or weight < 0 for weight in (args.content_weight, args.style_weight)):
        parser.error("loss weights must be finite and non-negative")
    if args.seed is not None and not 0 <= args.seed < 2**64:
        parser.error("--seed must be between 0 and 2**64 - 1")

    output = args.output_path
    for path in (args.content_image_path, args.style_image_path):
        if not path.is_file():
            parser.error(f"input image does not exist: {path}")
        if path.resolve() == output.resolve() or (output.is_file() and output.samefile(path)):
            parser.error(f"output would overwrite input image: {path}")
    if not output.parent.is_dir() or output.is_dir():
        parser.error(f"output must be a file in an existing directory: {output}")
    if Image.registered_extensions().get(output.suffix.lower()) not in Image.SAVE:
        parser.error(f"unsupported output extension: {output.suffix or '(none)'}")

    frames = None
    if args.save_every is not None:
        frames = output.with_suffix(output.suffix + ".frames")
        if frames.exists():
            parser.error(f"checkpoint directory already exists: {frames}")

    try:
        content = load_image(args.content_image_path, args.size)
        style = load_image(args.style_image_path, int(style_size), min_side=64)
        if frames is not None:
            frames.mkdir()
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        parser.error(str(error))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
    for index, layer in enumerate(model):
        if isinstance(layer, torch.nn.MaxPool2d):
            model[index] = torch.nn.AvgPool2d(kernel_size=2, stride=2)

    target = stylize(
        content.to(device), style.to(device), model.to(device), steps=args.steps, lr=args.lr,
        content_weight=args.content_weight, style_weight=args.style_weight,
        init=args.init, seed=args.seed, save_every=args.save_every, frames=frames,
    )
    save_image(target, output)


if __name__ == "__main__":
    cli()
