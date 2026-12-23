# Community benchmark registry

Submit one JSON and its matching PNG per backend in a pull request. Warm the VGG-19 cache with the bundled demo first. From the checkout, name the directory after the code revision and hardware. Include the full commit SHA and how you installed PyTorch in the pull request so others can reproduce the run.

```sh
run="benchmarks/submissions/$(git rev-parse --short HEAD)-my-machine"
mkdir -p "$run"
python -m benchmarks.compare cpu "$run/cpu.png" --report "$run/cpu.json" --hardware "Your CPU model"
```

Repeat for `cuda` or `mps` if available. Keep each JSON and PNG together. To compare submissions, pass their JSON paths to `python -m benchmarks.report` and redirect to `benchmark.html` in the current directory. Put the reference first. Use the same revision for visual comparisons and compare backends on the same machine when measuring relative speed.
