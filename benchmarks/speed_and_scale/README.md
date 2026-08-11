# GPU speed-and-scale benchmark

Self-contained benchmark behind `residency_rss_benchmark.png`, isolating the two
changes on this branch: **#1 K residency** (speed) and **#2 reduced-form RSS**
(scale). See [`../../docs/gpu_speed_and_scale.md`](../../docs/gpu_speed_and_scale.md)
for the writeup.

![figure](residency_rss_benchmark.png)

## Reproduce

Regenerate the figure from the measured data (no GPU needed):

```
python plot_residency_rss.py
```

Re-measure on an A100 (needs `cuml`/`cupy`, the datasets, and rewrites the JSONs):

```
python bench_residency_rss.py      # per-iteration time + memory (#1/#2), GSE + cd34
python bench_rss_impact.py         # RSS step: dense n x n vs reduced form
python bench_cd34_convergence.py   # CPU vs GPU convergence on cd34 (same result)
```

## Files

| file | role |
|---|---|
| `plot_residency_rss.py` | builds the 6-panel figure from the JSON data |
| `bench_residency_rss.py` / `bench_rss_impact.py` / `bench_cd34_convergence.py` | measurement scripts |
| `residency_rss.json` / `rss_impact.json` / `cd34_convergence.json` | measured data |
| `scaling_data.json` | real-data CPU/GPU per-iter + memory to 208k (A100) |
| `residency_rss_benchmark.png` / `.pdf` | the figure |
