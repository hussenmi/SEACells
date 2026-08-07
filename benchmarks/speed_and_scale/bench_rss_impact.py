"""RSS-work impact: the reduced-form objective vs the original dense n x n reconstruction.

For real kernels (cd34 ATAC + GSE155249 subsampled up the size axis) we time two
ways to evaluate the SEACells objective ||M - MBA||, using the SAME real M, K and
random valid A, B (values are irrelevant to time/memory, only shapes + M sparsity):

  * OLD  : form the dense n x n reconstruction R = (M@B)@A, then ||M - R||   <-- original
  * OURS : reduced form ||M||^2 - 2 tr(KBA) + tr(B^T K B  A A^T)  (O(n*s))   <-- reduced RSS

No Frank-Wolfe / no B-updates here -- this isolates the RSS work only.
We record RSS-step time for both (OLD marked OOM if the n x n array won't fit),
and the peak *dense* array each method must materialize (exact: n^2 vs n*k floats).
"""
import sys
import json
import time
import warnings

import numpy as np
import cupy as cp
import anndata as ad_io

sys.path.insert(0, "/data1/peerd/ibrahih3/SEACells")
from SEACells.model import SEACellsModel

GSE = "/data1/peerd/ibrahih3/cs_agent/test_data/GSE155249_main.h5ad"
CD34 = "/data1/peerd/ibrahih3/SEACells/data/cd34_multiome_atac.h5ad"
GSE_SIZES = [6881, 15000, 30000, 45000, 60000, 77146]
REP = 5


def sync():
    cp.cuda.runtime.deviceSynchronize()


def median_time(fn, rep):
    ts = []
    for _ in range(rep):
        sync(); t0 = time.perf_counter()
        fn()
        sync(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def measure(model):
    """Return dict of RSS-step timings + shapes for the built model."""
    xp = model.xp
    n = model.kernel_matrix.shape[0]
    k = model.k
    A = xp.asarray(np.random.rand(k, n).astype(np.float32))
    B = xp.asarray(np.random.rand(n, k).astype(np.float32))

    # OURS: reduced-form RSS
    t_new = median_time(lambda: model.compute_RSS(A, B), REP)

    # OLD: dense n x n reconstruction, ||M - R||
    def old_rss():
        R = (model.kernel_matrix.dot(B)).dot(A)     # (n, k) then (n, n) dense
        diff = model.kernel_matrix - R              # sparse - dense -> dense (n, n)
        _ = float(cp.sqrt((diff * diff).sum()))
    try:
        t_old = median_time(old_rss, 3)
        old_ok = True
    except cp.cuda.memory.OutOfMemoryError:
        t_old, old_ok = None, False
        cp.get_default_memory_pool().free_all_blocks()

    return dict(n=n, k=k,
                rss_new_s=t_new, rss_old_s=t_old, old_fits=old_ok,
                old_dense_bytes=float(n) * n * 4,      # n x n float32
                our_dense_bytes=float(n) * k * 4)      # n x k float32 (largest dense array)


def build_and_measure(label, path, build_on, n_sub=None):
    a = ad_io.read_h5ad(path)
    if n_sub is not None and n_sub < a.n_obs:
        a = a[:n_sub].copy()
    k = a.n_obs // 75
    model = SEACellsModel(a, build_kernel_on=build_on, n_SEACells=k, use_gpu=True, verbose=False)
    model.construct_kernel_matrix()
    sync()
    res = measure(model)
    res["label"] = label
    tag = f"OLD {res['rss_old_s']*1000:.1f}ms" if res["old_fits"] else "OLD=OOM"
    print(f"  {label:14} n={res['n']:>6} k={res['k']:>4}  "
          f"OURS {res['rss_new_s']*1000:6.2f}ms  {tag}", flush=True)
    del model, a
    cp.get_default_memory_pool().free_all_blocks()
    return res


def main():
    warnings.filterwarnings("ignore")
    np.random.seed(0)
    results = []
    print("cd34 (ATAC, X_svd):", flush=True)
    results.append(build_and_measure("cd34", CD34, "X_svd"))
    print("GSE155249 (RNA, X_pca) scaling:", flush=True)
    for n in GSE_SIZES:
        results.append(build_and_measure(f"GSE_{n}", GSE, "X_pca", n_sub=n))
    out = "/data1/peerd/ibrahih3/SEACells/benchmarks/speed_and_scale/rss_impact.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {out}", flush=True)


if __name__ == "__main__":
    main()
