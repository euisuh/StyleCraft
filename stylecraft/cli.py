import argparse
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from PIL import Image

from .pipeline import transfer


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
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        raise SystemExit(130) from None
