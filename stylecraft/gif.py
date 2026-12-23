import argparse
from pathlib import Path

from PIL import Image, ImageOps

from .images import atomic_save

MAX_FRAMES = 120
MAX_FRAME_PIXELS = 1_048_576
MAX_FRAME_BYTES = 8 * 1024 * 1024


def cli(argv=None):
    parser = argparse.ArgumentParser(description="Animate StyleCraft PNG checkpoints")
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)

    paths = [
        path for path in args.frames.glob("step-*.png") if path.stem[5:].isdecimal()
    ]
    paths.sort(key=lambda path: int(path.stem[5:]))
    if not paths:
        parser.error(f"no checkpoint PNGs in {args.frames}")
    if args.output.suffix.lower() != ".gif" or not args.output.parent.is_dir():
        parser.error("output must be a .gif file in an existing directory")

    if len(paths) > MAX_FRAMES:
        last = len(paths) - 1
        paths = [paths[index * last // (MAX_FRAMES - 1)] for index in range(MAX_FRAMES)]

    frames = []
    try:
        for path in paths:
            with path.open("rb") as handle:
                handle.seek(0, 2)
                if handle.tell() > MAX_FRAME_BYTES:
                    raise ValueError(
                        f"{path}: checkpoint exceeds {MAX_FRAME_BYTES:,} encoded bytes"
                    )
                handle.seek(0)
                with Image.open(handle, formats=("PNG",)) as image:
                    if image.width * image.height > MAX_FRAME_PIXELS:
                        raise ValueError(
                            f"{path}: checkpoint exceeds {MAX_FRAME_PIXELS:,} pixels"
                        )
                    image.thumbnail((480, 480), Image.Resampling.LANCZOS)
                    frame = image.convert("RGB")
                frame.info.clear()
                frames.append(frame)
        canvas = max(
            (frame.size for frame in frames), key=lambda size: size[0] * size[1]
        )
        frames = [
            ImageOps.pad(frame, canvas, Image.Resampling.LANCZOS).quantize()
            for frame in frames
        ]
        atomic_save(
            frames[0],
            args.output,
            format="GIF",
            save_all=True,
            append_images=frames[1:],
            duration=[180] * (len(frames) - 1) + [1200],
            loop=0,
        )
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        parser.error(str(error))
