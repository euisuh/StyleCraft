"""Compare benchmark JSON files in an HTML report. The first run is the reference."""

import argparse
import json
import math
from html import escape
from os.path import relpath
from pathlib import Path
from shutil import copyfile
from statistics import median
from urllib.parse import quote

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import avg_pool2d

from stylecraft.images import MAX_RESIZED_PIXELS

MAX_PNG_BYTES = 8 * 1024 * 1024
MAX_JSON_BYTES = 16 * 1024
PROTOCOL_FIELDS = ("warmup_steps", "steps", "size", "optimizer", "threads")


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
    for field in ("warmup_steps", "steps", "size", "threads"):
        if field in run and (type(run[field]) is not int or run[field] < 1):
            raise ValueError(f"{field} must be a positive integer")
    if "optimizer" in run and run["optimizer"] not in ("adam", "lbfgs"):
        raise ValueError("optimizer must be adam or lbfgs")
    if "trial_seconds" in run:
        trials = run["trial_seconds"]
        if (
            not isinstance(trials, list)
            or not 1 <= len(trials) <= 30
            or any(
                type(t) not in (int, float) or not math.isfinite(t) or t < 0
                for t in trials
            )
        ):
            raise ValueError(
                "trial_seconds must contain 1–30 finite non-negative numbers"
            )
        if round(median(trials), 3) != run["seconds"]:
            raise ValueError("seconds must be the trial median rounded to milliseconds")
    directory = path.parent.resolve()
    location = Path(run["output"])
    if not allow_external and location.anchor:
        raise ValueError("output must be inside the submission directory")
    unresolved = directory / location
    output = unresolved.resolve()
    if not allow_external and not output.is_relative_to(directory):
        raise ValueError("output must be inside the submission directory")
    if not allow_external and any(
        part.is_symlink()
        for part in (unresolved, *unresolved.parents)
        if part.is_relative_to(directory)
    ):
        raise ValueError("output cannot be a symlink or use a symlink directory")
    if output.suffix.lower() != ".png" or not output.is_file():
        raise ValueError("output must be a regular PNG file")
    return run, output


def read_luma(path):
    with Path(path).open("rb") as handle:
        handle.seek(0, 2)
        if handle.tell() > MAX_PNG_BYTES:
            raise ValueError(f"{path}: PNG exceeds {MAX_PNG_BYTES:,} encoded bytes")
        handle.seek(24)  # PNG IHDR bit depth, including RGB downsampled by Pillow.
        depth = handle.read(1)
        handle.seek(0)
        with Image.open(handle, formats=("PNG",)) as image:
            if depth == b"\x10":
                raise ValueError(f"{path}: 16-bit PNGs are unsupported")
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
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        help="Write the dashboard and validated previews to a new directory",
    )
    parser.add_argument("--allow-external-output", action="store_true")
    parser.add_argument(
        "--check-regressions",
        action="store_true",
        help="Flag slowdowns on the reference machine",
    )
    args = parser.parse_args(argv)
    if args.artifact_dir is not None and args.registry is None:
        parser.error("--artifact-dir requires --registry")
    if args.registry is not None:
        if not args.registry.is_dir():
            parser.error("--registry must be a directory")
        if args.allow_external_output:
            parser.error("--registry requires confined output paths")
        if args.reports:
            parser.error("--registry discovers reports without positional arguments")
        root = args.registry.resolve()
        for submission in sorted(root.glob("*/*.json")):
            if submission.is_symlink() or submission.parent.is_symlink():
                parser.error(f"{submission}: registry submissions cannot be symlinks")
            args.reports.append(submission)
        if args.reports:
            pointer = root / "REFERENCE"
            try:
                if pointer.is_symlink() or not pointer.is_file():
                    raise ValueError("REFERENCE must name a submission JSON")
                with pointer.open("rb") as handle:
                    selection = handle.read(MAX_JSON_BYTES + 1)
                location = Path(selection.decode("utf-8").strip())
                selected = root / location
                if (
                    len(selection) > MAX_JSON_BYTES
                    or location.anchor
                    or selected not in args.reports
                ):
                    raise ValueError("REFERENCE must name a discovered submission JSON")
            except (OSError, ValueError) as error:
                parser.error(f"{pointer}: {error}")
            args.reports.remove(selected)
            args.reports.insert(0, selected)
    elif not args.reports:
        parser.error("provide reports or --registry")
    rows = []
    revisions = set()
    protocols = set()
    previews = []
    try:
        for path in args.reports:
            run, output = read_run(path, args.allow_external_output)
            result = read_luma(output)
            if not rows:
                reference = result
                baseline = run
            score = structural_similarity(reference, result)
            if args.artifact_dir is not None:
                preview_url = f"preview-{len(previews) + 1}.png"
                previews.append((output, preview_url))
            else:
                try:
                    preview_url = quote(Path(relpath(output)).as_posix())
                except ValueError:
                    preview_url = output.as_uri()
            provenance = (run.get("stylecraft_version"), run.get("commit"))
            revisions.add(provenance)
            protocol_key = tuple(run.get(field) for field in PROTOCOL_FIELDS)
            protocols.add(protocol_key)
            warmup_steps, steps, size, optimizer, threads = protocol_key
            protocol = (
                f"{steps} {optimizer} steps at a {size} px short side, "
                f"{threads} threads, {warmup_steps} warm-up steps"
                if None not in protocol_key
                else "Incomplete timing protocol"
            )
            package_version, commit = (
                escape(value or "unknown") for value in provenance
            )
            memory = [
                "n/a" if run.get(field) is None else f"{run[field]:.1f}"
                for field in ("peak_host_mib", "device_mib")
            ]
            timing = f"{run['seconds']:.3f}"
            trials = run.get("trial_seconds", ())
            if len(trials) > 1:
                timing += f"<br>{len(trials)} trials"
                if len(trials) >= 6:
                    timing += f"<br>≥95% CI [{min(trials):.3f}, {max(trials):.3f}]"
            if run.get("device_mib") is not None and run["device"] == "mps":
                memory[1] += "<br>allocated at end"
            if (
                args.check_regressions
                and None not in protocol_key
                and None not in (baseline.get(f) for f in PROTOCOL_FIELDS)
                and baseline.get("commit")
                and run.get("commit")
                and baseline["commit"] != run["commit"]
                and all(
                    baseline.get(field) == run.get(field)
                    for field in (
                        "device",
                        "hardware",
                        "platform",
                        "torch",
                        *PROTOCOL_FIELDS,
                    )
                )
                and (baseline_ms := round(baseline["seconds"] * 1000)) > 0
                and round(run["seconds"] * 1000) * 10 >= baseline_ms * 11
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
    dashboard = (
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
<p>SSIM measures luminance similarity to the reference in the first row.
Timings show the median when multiple trials are provided.</p>
"""
        + "".join(f"<p>{notice}</p>" for notice in notices)
        + """<section><table>
<thead><tr><th scope="col">Backend<th scope="col">Environment
<th scope="col">Seconds<th scope="col">Peak host MiB<th scope="col">Device MiB
<th scope="col">SSIM<th scope="col">Output</thead><tbody>"""
        + "\n".join(rows)
        + "</tbody></table></section></html>"
    )
    if args.artifact_dir is None:
        print(dashboard)
    else:
        try:
            args.artifact_dir.mkdir()
            for source, name in previews:
                copyfile(source, args.artifact_dir / name)
            (args.artifact_dir / "benchmark.html").write_text(
                dashboard, encoding="utf-8"
            )
        except OSError as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
