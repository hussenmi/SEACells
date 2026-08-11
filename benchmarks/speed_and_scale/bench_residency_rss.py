"""Measure the effect of #1 (K resident on GPU) and #2 (reduced-form RSS), no B-updates.

Everything below uses the naive B-update, so this isolates residency + RSS only.
For each size we build the real kernel, then time the per-iteration pieces with
random valid A, B (values do not affect timing, only shapes + K sparsity):

  t_A       : _updateA               (GPU compute, K resident)
  t_Bnaive  : _updateB               (GPU compute, K resident)
  t_rss_new : compute_RSS            (reduced form, #2)
  t_upload  : cost of copying K from host to GPU once (what the original paid
              twice per iter, inside _updateA and _updateB)  -> this is #1
  t_rss_cpu : old dense n x n reconstruction on the host (what the original did
              every iter)  -> measured only where host memory allows

From these:
  original gpu.py per-iter = (t_A + t_upload) + (t_Bnaive + t_upload) + t_rss_cpu
  + residency (#1)         =  t_A + t_Bnaive + t_rss_cpu
  + reduced RSS (#2)       =  t_A + t_Bnaive + t_rss_new
"""
import sys
import json
import time
import warnings

import numpy as np
import scipy.sparse
import cupy as cp
import cupyx.scipy.sparse as csp
import anndata as ad_io

sys.path.insert(0, "/data1/peerd/ibrahih3/SEACells")
from SEACells.model import SEACellsModel

GSE = "/data1/peerd/ibrahih3/cs_agent/test_data/GSE155249_main.h5ad"
CD34 = "/data1/peerd/ibrahih3/SEACells/data/cd34_multiome_atac.h5ad"
GSE_SIZES = [15000, 30000, 45000, 60000, 77146]
CPU_RSS_MAX = 30000     # measure host n x n reconstruction only up to here


def sync():
    cp.cuda.runtime.deviceSynchronize()


def med_gpu(fn, rep=5):
    ts = []
    for _ in range(rep):
        sync(); t0 = time.perf_counter(); fn(); sync(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def med_cpu(fn, rep=2):
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def measure(model, want_cpu_rss):
    xp = model.xp
    n = model.kernel_matrix.shape[0]; k = model.k
    A = xp.asarray(np.random.rand(k, n).astype(np.float32))
    B = xp.asarray(np.random.rand(n, k).astype(np.float32))

    t_A = med_gpu(lambda: model._updateA(B, A))
    t_Bn = med_gpu(lambda: model._updateB(A, B))
    t_rss_new = med_gpu(lambda: model.compute_RSS(A, B))

    K_host = model.K.get()                       # scipy sparse on host
    t_up = med_gpu(lambda: csp.csr_matrix(K_host))

    free0, total = cp.cuda.runtime.memGetInfo()
    _ = model._updateA(B, A); _ = model._updateB(A, B); _ = model.compute_RSS(A, B); sync()
    free1, _ = cp.cuda.runtime.memGetInfo()
    mem_gb = (total - min(free0, free1)) / 1e9

    t_rss_cpu = None
    if want_cpu_rss and n <= CPU_RSS_MAX:
        M_h = model.kernel_matrix.get(); A_h = A.get(); B_h = B.get()

        def old_cpu():
            R = (M_h @ B_h) @ A_h
            _ = float(np.sqrt(((M_h - R) ** 2).sum()))
        t_rss_cpu = med_cpu(old_cpu)

    return dict(n=n, k=k, t_A=t_A, t_Bnaive=t_Bn, t_rss_new=t_rss_new,
                t_upload=t_up, t_rss_cpu=t_rss_cpu, mem_gb=mem_gb)


def build(path, build_on, n_sub=None):
    a = ad_io.read_h5ad(path)
    if n_sub is not None and n_sub < a.n_obs:
        a = a[:n_sub].copy()
    k = a.n_obs // 75
    m = SEACellsModel(a, build_kernel_on=build_on, n_SEACells=k, use_gpu=True, verbose=False)
    m.construct_kernel_matrix(); sync()
    return m, a


def main():
    warnings.filterwarnings("ignore"); np.random.seed(0)
    out = []
    print("cd34 (X_svd):", flush=True)
    m, a = build(CD34, "X_svd"); r = measure(m, want_cpu_rss=True); r["label"] = "cd34"; out.append(r)
    print(f"  n={r['n']} k={r['k']}  A {r['t_A']*1e3:.1f}  Bnaive {r['t_Bnaive']*1e3:.1f}  "
          f"rss_new {r['t_rss_new']*1e3:.1f}  upload {r['t_upload']*1e3:.1f} ms  mem {r['mem_gb']:.2f}GB", flush=True)
    del m, a; cp.get_default_memory_pool().free_all_blocks()
    print("GSE155249 (X_pca):", flush=True)
    for n in GSE_SIZES:
        m, a = build(GSE, "X_pca", n_sub=n); r = measure(m, want_cpu_rss=True); r["label"] = f"GSE_{n}"; out.append(r)
        cr = f"{r['t_rss_cpu']:.2f}s" if r["t_rss_cpu"] else "skip"
        print(f"  n={r['n']} k={r['k']}  A {r['t_A']*1e3:.1f}  Bnaive {r['t_Bnaive']*1e3:.1f}  "
              f"rss_new {r['t_rss_new']*1e3:.1f}  upload {r['t_upload']*1e3:.1f} ms  "
              f"rss_cpu {cr}  mem {r['mem_gb']:.2f}GB", flush=True)
        del m, a; cp.get_default_memory_pool().free_all_blocks()
    p = "/data1/peerd/ibrahih3/SEACells/benchmarks/speed_and_scale/residency_rss.json"
    json.dump(out, open(p, "w"), indent=2)
    print("wrote", p, flush=True)


if __name__ == "__main__":
    main()
