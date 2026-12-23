"""Benchmark the bundled demo on one backend per process."""

import argparse
import json
import platform
import resource
from os.path import relpath
from pathlib import Path
from time import perf_counter

import torch

from stylecraft import transfer
from stylecraft.model import resolve_device


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "cuda", "mps"))
    parser.add_argument("output", type=Path, help="PNG for visual comparison")
    parser.add_argument("--report", type=Path, help="Write portable JSON metadata")
    parser.add_argument("--hardware", help="Hardware model to show in the report")
    args = parser.parse_args(argv)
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

    assets = Path(__file__).resolve().parents[1] / "assets"
    torch.set_num_threads(4)
    start = perf_counter()
    transfer(
        assets / "blue-marble.jpeg",
        assets / "starry-night.jpeg",
        args.output,
        device=device,
        size=192,
        steps=50,
    )
    elapsed = perf_counter() - start
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_unit = 1 if platform.system() == "Darwin" else 1024
    metadata = json.dumps(
        {
            "device": device,
            "platform": platform.platform(),
            "hardware": args.hardware
            or (
                torch.cuda.get_device_name() if device == "cuda" else platform.machine()
            ),
            "torch": str(torch.__version__),
            "seconds": round(elapsed, 3),
            "peak_host_mib": round(peak_rss * rss_unit / 2**20, 1),
            "output": (
                relpath(output, args.report.parent.resolve())
                if args.report is not None
                else str(output)
            ),
        }
    )
    if args.report is None:
        print(metadata)
    else:
        with args.report.open("x", encoding="utf-8") as handle:
            handle.write(metadata + "\n")


if __name__ == "__main__":
    main()
