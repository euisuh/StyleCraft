"""Compare benchmark JSON files in an HTML report. The first run is the reference."""

import argparse
import json
from html import escape
from os.path import relpath
from pathlib import Path
from urllib.parse import quote

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import avg_pool2d

from stylecraft.images import MAX_RESIZED_PIXELS

MAX_PNG_BYTES = 8 * 1024 * 1024


def read_luma(path):
    with Path(path).open("rb") as handle:
        handle.seek(0, 2)
        if handle.tell() > MAX_PNG_BYTES:
            raise ValueError(f"{path}: PNG exceeds {MAX_PNG_BYTES:,} encoded bytes")
        handle.seek(0)
        with Image.open(handle, formats=("PNG",)) as image:
            if image.width * image.height > MAX_RESIZED_PIXELS:
                raise ValueError(f"{path}: PNG exceeds {MAX_RESIZED_PIXELS:,} pixels")
            return (
                torch.from_numpy(np.array(image.convert("L"), dtype=np.float64)) / 255
            )


def structural_similarity(reference, result):
    if reference.shape != result.shape or min(reference.shape) < 8:
        raise ValueError("SSIM requires matching images at least 8 × 8 px")
    moments = torch.stack(
        (reference, result, reference.square(), result.square(), reference * result)
    )
    x, y, xx, yy, xy = avg_pool2d(moments, 8, stride=1)
    luminance = (2 * x * y + 0.01**2) / (x.square() + y.square() + 0.01**2)
    structure = (2 * (xy - x * y) + 0.03**2) / (
        xx - x.square() + yy - y.square() + 0.03**2
    )
    return (luminance * structure).mean().item()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args(argv)
    rows = []
    try:
        for path in args.reports:
            run = json.loads(path.read_text(encoding="utf-8"))
            output = path.parent / run["output"]
            result = read_luma(output)
            if not rows:
                reference = result
            score = structural_similarity(reference, result)
            preview_url = quote(Path(relpath(output.resolve())).as_posix())
            rows.append(
                f'<tr><th scope="row">{escape(run["device"])}'
                f"<td>{escape(run['hardware'])}<br>{escape(run['platform'])}"
                f"<br>PyTorch {escape(run['torch'])}"
                f"<td>{run['seconds']:.3f}<td>{run['peak_host_mib']:.1f}"
                f'<td>{score:.4f}<td><img src="{preview_url}" alt="Stylized output">'
            )
    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
        Image.DecompressionBombError,
    ) as error:
        parser.error(f"{path}: {error}")

    print(
        """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>StyleCraft backend benchmark</title>
<style>
body {font: 1rem system-ui, sans-serif; margin: 2rem auto; max-width: 70rem; padding: 0 1rem}
section {overflow-x: auto}
table {border-collapse: collapse; width: 100%; text-align: left}
th, td {padding: .75rem; border-bottom: 1px solid #aaa; vertical-align: top}
img {width: 10rem; height: auto}
</style>
<h1>StyleCraft backend benchmark</h1>
<p>50 Adam steps at a 192 px short side. SSIM measures luminance similarity to the first row.</p>
<section><table>
<thead><tr><th scope="col">Backend<th scope="col">Environment
<th scope="col">Seconds<th scope="col">Peak host MiB
<th scope="col">SSIM<th scope="col">Output</thead><tbody>"""
        + "\n".join(rows)
        + "</tbody></table></section></html>"
    )


if __name__ == "__main__":
    main()
