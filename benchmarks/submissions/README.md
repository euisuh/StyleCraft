# Community benchmark registry

Submit one JSON and its matching PNG per backend in a pull request. Use a clean checkout and name the directory after the code revision and hardware. The JSON records the checked-out commit, installed StyleCraft version, PyTorch version, platform, and hardware label. Include how you installed PyTorch in the pull request so others can reproduce the run.

```sh
run="benchmarks/submissions/$(git rev-parse --short HEAD)-my-machine"
mkdir -p "$run"
python -m benchmarks.compare cpu "$run/cpu.png" --report "$run/cpu.json" --hardware "Your CPU model"
```

Repeat for `cuda` or `mps` if available. Keep each JSON and PNG together, with a relative PNG path in the JSON. Use the same revision for visual comparisons and compare backends on the same machine when measuring relative speed.

Download the `benchmark-dashboard` artifact from a completed [main-branch CI run](https://github.com/euisuh/StyleCraft/actions/workflows/ci.yml?query=branch%3Amain), extract it, and open `benchmark.html`. CI discovers runs in folder and filename order, using the first run as the SSIM reference. Build the same dashboard locally from the repository root.

```sh
python -m benchmarks.report --registry benchmarks/submissions > benchmark.html
```

For a timing regression check, run both revisions on the same physical machine and pass the older report first.

```sh
python -m benchmarks.report baseline/cpu.json candidate/cpu.json --check-regressions > benchmark.html
```

The report flags runs at least 10% slower when the commits differ and the backend, hardware label, platform, PyTorch version, and warm-up protocol match. Repeat flagged runs to check for measurement noise.
