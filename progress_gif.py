import argparse
from pathlib import Path

from PIL import Image


def cli(argv=None):
    parser = argparse.ArgumentParser(description="Animate StyleCraft PNG checkpoints")
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)

    paths = [path for path in args.frames.glob("step-*.png") if path.stem[5:].isdecimal()]
    paths.sort(key=lambda path: int(path.stem[5:]))
    if not paths:
        parser.error(f"no checkpoint PNGs in {args.frames}")
    if args.output.suffix.lower() != ".gif" or not args.output.parent.is_dir():
        parser.error("output must be a .gif file in an existing directory")

    frames = []
    for path in paths:
        with Image.open(path) as image:
            image.thumbnail((480, 480), Image.Resampling.LANCZOS)
            frames.append(image.convert("P", palette=Image.Palette.ADAPTIVE))
    frames[0].save(
        args.output, save_all=True, append_images=frames[1:],
        duration=[180] * (len(frames) - 1) + [1200], loop=0,
    )


if __name__ == "__main__":
    cli()
