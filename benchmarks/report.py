"""Compare benchmark JSON files in an HTML report. The first run is the reference."""

import argparse
import json
import math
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
MAX_JSON_BYTES = 16 * 1024


def read_run(path, allow_external=False):
    if not path.is_file():
        raise ValueError("report must be a regular JSON file")
    with path.open("rb") as handle:
        encoded = handle.read(MAX_JSON_BYTES + 1)
    if len(encoded) > MAX_JSON_BYTES:
        raise ValueError(f"report exceeds {MAX_JSON_BYTES:,} encoded bytes")
    run = json.loads(encoded.decode("utf-8"))
    if not isinstance(run, dict):
        raise TypeError("report must be a JSON object")
    for field in ("device", "hardware", "platform", "torch", "output"):
        if not isinstance(run.get(field), str) or not run[field].strip():
            raise ValueError(f"{field} must be a nonempty string")
        run[field].encode("utf-8")
    for field in ("stylecraft_version", "commit"):
        value = run.get(field)
        if value is not None:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be a nonempty string or null")
            value.encode("utf-8")
    for field in ("seconds", "peak_host_mib", "device_mib"):
        value = run.get(field)
        if value is None and field != "seconds":
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{field} must be a finite non-negative number")
    if "warmup_steps" in run and (
        type(run["warmup_steps"]) is not int or run["warmup_steps"] < 1
    ):
        raise ValueError("warmup_steps must be a positive integer")
    directory = path.parent.resolve()
    location = Path(run["output"])
    if not allow_external and location.anchor:
        raise ValueError("output must be inside the submission directory")
    output = (directory / location).resolve()
    if not allow_external and not output.is_relative_to(directory):
        raise ValueError("output must be inside the submission directory")
    if output.suffix.lower() != ".png" or not output.is_file():
        raise ValueError("output must be a regular PNG file")
    return run, output


def read_luma(path):
    with Path(path).open("rb") as handle:
        handle.seek(0, 2)
        if handle.tell() > MAX_PNG_BYTES:
            raise ValueError(f"{path}: PNG exceeds {MAX_PNG_BYTES:,} encoded bytes")
        handle.seek(0)
        with Image.open(handle, formats=("PNG",)) as image:
            if image.width * image.height > MAX_RESIZED_PIXELS:
                raise ValueError(f"{path}: PNG exceeds {MAX_RESIZED_PIXELS:,} pixels")
            if (
                getattr(image, "is_animated", False)
                or "A" in image.getbands()
                or "transparency" in image.info
            ):
                raise ValueError(f"{path}: expected an opaque, still PNG")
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
    parser.add_argument("reports", type=Path, nargs="*")
    parser.add_argument("--registry", type=Path, help="Discover submissions by folder")
    parser.add_argument("--allow-external-output", action="store_true")
    parser.add_argument(
        "--check-regressions",
        action="store_true",
        help="Flag slowdowns on the reference machine",
    )
    args = parser.parse_args(argv)
    if args.registry is not None:
        if not args.registry.is_dir():
            parser.error("--registry must be a directory")
        if args.allow_external_output:
            parser.error("--registry requires confined output paths")
        root = args.registry.resolve()
        for submission in sorted(root.glob("*/*.json")):
            if submission.is_symlink() or submission.parent.is_symlink():
                parser.error(f"{submission}: registry submissions cannot be symlinks")
            args.reports.append(submission)
    elif not args.reports:
        parser.error("provide reports or --registry")
    rows = []
    revisions = set()
    protocols = set()
    try:
        for path in args.reports:
            run, output = read_run(path, args.allow_external_output)
            result = read_luma(output)
            if not rows:
                reference = result
                baseline = run
            score = structural_similarity(reference, result)
            try:
                preview_url = quote(Path(relpath(output)).as_posix())
            except ValueError:
                preview_url = output.as_uri()
            provenance = (run.get("stylecraft_version"), run.get("commit"))
            revisions.add(provenance)
            warmup_steps = run.get("warmup_steps")
            protocols.add(warmup_steps)
            protocol = (
                f"Warm-up steps {warmup_steps}"
                if warmup_steps is not None
                else "Unspecified timing protocol"
            )
            package_version, commit = (
                escape(value or "unknown") for value in provenance
            )
            memory = [
                "n/a" if run.get(field) is None else f"{run[field]:.1f}"
                for field in ("peak_host_mib", "device_mib")
            ]
            timing = f"{run['seconds']:.3f}"
            if (
                args.check_regressions
                and baseline.get("warmup_steps")
                and baseline.get("commit")
                and run.get("commit")
                and baseline["commit"] != run["commit"]
                and all(
                    baseline[field] == run.get(field)
                    for field in (
                        "device",
                        "hardware",
                        "platform",
                        "torch",
                        "warmup_steps",
                    )
                )
                and baseline["seconds"] > 0
                and run["seconds"] >= 1.10 * baseline["seconds"]
            ):
                timing += "<br>≥10% slower than reference"
            rows.append(
                f'<tr><th scope="row">{escape(run["device"])}'
                f"<td>{escape(run['hardware'])}<br>{escape(run['platform'])}"
                f"<br>PyTorch {escape(run['torch'])}"
                f"<br>StyleCraft {package_version}<br>Commit {commit}<br>{protocol}"
                f"<td>{timing}<td>{memory[0]}<td>{memory[1]}"
                f'<td>{score:.4f}<td><img src="{preview_url}" alt="Stylized output">'
            )
    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
        OverflowError,
        RecursionError,
        RuntimeError,
        Image.DecompressionBombError,
    ) as error:
        parser.error(f"{path}: {error}")

    notices = []
    if len(revisions) > 1:
        notices.append("Runs span different or unknown StyleCraft revisions.")
    if len(protocols) > 1:
        notices.append(
            "Runs use different timing protocols. Compare timings within one protocol."
        )
    if not rows:
        notices.append("No submissions yet.")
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
"""
        + "".join(f"<p>{notice}</p>" for notice in notices)
        + """<section><table>
<thead><tr><th scope="col">Backend<th scope="col">Environment
<th scope="col">Seconds<th scope="col">Peak host MiB<th scope="col">Device MiB
<th scope="col">SSIM<th scope="col">Output</thead><tbody>"""
        + "\n".join(rows)
        + "</tbody></table></section></html>"
    )


if __name__ == "__main__":
    main()
