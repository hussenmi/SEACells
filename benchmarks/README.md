# SEACells GPU benchmarks

Reproducible performance + correctness benchmarks for the unified CPU/GPU
implementation (`SEACells/model.py`) vs the legacy backends.

## Figure

![benchmark](seacells_gpu_benchmark.png)

- **A. Our incremental GPU opts** (per-iter, n=15k) — a cumulative ladder where each bar
  adds one optimization, stacked by component (`A-update` / `B-update` / `RSS`) so you see
  *what each change shrinks*: original `gpu.py` (5.18s) → **+ resident** (no K re-upload;
  shrinks A & B → 3.97s) → **+ GPU RSS** (deletes the n×n RSS, 2.7s→0.02s → 1.30s) →
  **+ incremental B-update** (1.02→0.38s → 0.66s). **7.8× vs the original.** (Residency +
  GPU-RSS were actually landed together in the rewrite; the bars *decompose* their
  contributions in logical order. One-time stages are in G.)
- **B. B-update micro-opts** (GPU, 50k) — the B-update column of A, zoomed at larger k:
  V0 naive → V1 gather → V2 scatter → V3 float64. **4.2×** (active at n≥15k).
- **C. Full-fit time & feasibility** (~50 iterations) — total wall-clock to fit, with
  1 min / 1 hour / 1 day reference lines. **unified GPU** stays under ~8 min even at 100k;
  **unified CPU** climbs into the "hours→days" *impractical* band (~n³); **original `gpu.py`**
  **✕ OOMs at ~60k** (CPU n×n RSS: 29→80 GB). The punchline: *at scale, the GPU version is the
  only feasible option.*
- **D. Speedup vs original `gpu.py`** — × faster as n grows (1.8× → 13×), then a hatched
  **OOM** bar where the original can no longer run at all.
- **E. GPU memory** — 100k cells in **3.2 GB** of an 80 GB A100.
- **F. Full-run breakdown** (cd34, 30 iters) — CPU vs GPU (**17× end-to-end**); the fit loop
  dominates.
- **G. One-time stages** — kernel build (**4×**) and greedy init (**3.6×**) *were* improved
  too; they're just invisible in F because the loop runs 30× and dwarfs them.
- **H. Correctness + scaling** — equivalence checks, and why the original can't scale.

## Reproduce

```bash
python benchmarks/collect_benchmarks.py   # writes bench_data.json (needs a CUDA GPU)
python benchmarks/plot_benchmarks.py      # writes seacells_gpu_benchmark.png/.pdf
```

`bench_data.json` holds the raw measured numbers. See `docs/SEACells_explained.md` for the
full method + optimization narrative.
