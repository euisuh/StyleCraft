"""Benchmark the bundled demo on one backend per process."""

import argparse
import json
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from os.path import relpath
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from stylecraft.core import stylize
from stylecraft.images import load_image, save_image
from stylecraft.model import load_model, resolve_device

ROOT = Path(__file__).resolve().parents[1]
STEPS, SIZE, OPTIMIZER, THREADS, WARMUP_STEPS = 50, 192, "adam", 4, 2
MAX_TRIALS = 30


def peak_host_mib():
    try:
        import resource
    except ImportError:
        return None
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_unit = 1 if platform.system() == "Darwin" else 1024
    return round(peak_rss * rss_unit / 2**20, 1)


def revision():
    try:
        package_version = version("stylecraft")
    except PackageNotFoundError:
        package_version = None
    if not (ROOT / ".git").exists():
        return package_version, None
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return package_version, commit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "cuda", "mps"))
    parser.add_argument("output", type=Path, help="PNG for visual comparison")
    parser.add_argument("--report", type=Path, help="Write portable JSON metadata")
    parser.add_argument("--hardware", help="Hardware model to show in the report")
    parser.add_argument(
        "--trials", type=int, default=1, help=f"Timed repetitions (1–{MAX_TRIALS})"
    )
    args = parser.parse_args(argv)
    if not 1 <= args.trials <= MAX_TRIALS:
        parser.error(f"--trials must be between 1 and {MAX_TRIALS}")
    if args.output.suffix.lower() != ".png":
        parser.error("output must be a PNG")
    output = args.output.resolve()
    if args.report is not None and (
        args.report.suffix.lower() != ".json" or args.report.exists()
    ):
        parser.error("--report must be a new JSON file")
    try:
        device = resolve_device(args.device)
    except ValueError as error:
        parser.error(str(error))

    assets = ROOT / "assets"
    content_path, style_path = assets / "blue-marble.jpeg", assets / "starry-night.jpeg"
    for path in (content_path, style_path):
        if output == path.resolve() or (output.is_file() and output.samefile(path)):
            parser.error(f"output would overwrite input image: {path}")
    if output.suffix.lower() != ".png" or not output.parent.is_dir() or output.is_dir():
        parser.error("output must resolve to a PNG file in an existing directory")
    torch.set_num_threads(THREADS)
    content = load_image(content_path, SIZE).to(device)
    style = load_image(style_path, 96, min_side=64).to(device)
    model = load_model().to(device)
    accelerator = {"cuda": torch.cuda, "mps": torch.mps}.get(device)
    stylize(
        content,
        style,
        model,
        steps=WARMUP_STEPS,
        optimizer_name=OPTIMIZER,
        progress=False,
    )
    if accelerator is not None:
        accelerator.synchronize()
    samples = []
    device_mib = None
    for trial in range(args.trials):
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        result = stylize(
            content, style, model, steps=STEPS, optimizer_name=OPTIMIZER, progress=False
        )
        if accelerator is not None:
            accelerator.synchronize()
        samples.append(round(perf_counter() - start, 3))
        if device == "cuda":
            device_mib = max(device_mib or 0, torch.cuda.max_memory_allocated() / 2**20)
        if trial < args.trials - 1:
            del result
    if device == "mps":
        device_mib = torch.mps.driver_allocated_memory() / 2**20
    host_mib = peak_host_mib()
    package_version, commit = revision()
    save_image(result, output)
    report_output = str(output)
    if args.report is not None:
        try:
            report_output = relpath(output, args.report.parent.resolve())
        except ValueError:
            # Windows paths on different drives have no relative form.
            pass
    metadata = json.dumps(
        {
            "device": device,
            "platform": platform.platform(),
            "hardware": args.hardware
            or (
                torch.cuda.get_device_name() if device == "cuda" else platform.machine()
            ),
            "torch": str(torch.__version__),
            "seconds": round(median(samples), 3),
            "trial_seconds": samples,
            "peak_host_mib": host_mib,
            "device_mib": device_mib,
            "stylecraft_version": package_version,
            "commit": commit,
            "warmup_steps": WARMUP_STEPS,
            "steps": STEPS,
            "size": SIZE,
            "optimizer": OPTIMIZER,
            "threads": THREADS,
            "output": report_output,
        }
    )
    if args.report is None:
        print(metadata)
    else:
        with args.report.open("x", encoding="utf-8") as handle:
            handle.write(metadata + "\n")


if __name__ == "__main__":
    main()
