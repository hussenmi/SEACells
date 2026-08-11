"""Science-unchanged check on cd34: CPU vs GPU (new), same kernel + same init.

Build the kernel and initialization once (on CPU), inject the identical kernel + init into
a GPU model, then run both fits and record the RSS-vs-iteration curve for each, plus the
final metacell-label agreement. Same optimum, same convergence -> the result is unchanged.
"""
import sys
import json
import warnings

import numpy as np
import cupyx.scipy.sparse as csp
import anndata as ad_io

sys.path.insert(0, "/data1/peerd/ibrahih3/SEACells")
from SEACells.model import SEACellsModel

CD34 = "/data1/peerd/ibrahih3/SEACells/data/cd34_multiome_atac.h5ad"
STEPS = 30


def run_steps(model, n):
    for _ in range(n):
        model.step()
    return list(model.RSS_iters), model.get_hard_assignments()["SEACell"].to_numpy()


def main():
    warnings.filterwarnings("ignore")
    np.random.seed(0)
    a = ad_io.read_h5ad(CD34)
    k = a.n_obs // 75

    # ---- CPU: build kernel + init, snapshot both ----
    cpu = SEACellsModel(a.copy(), build_kernel_on="X_svd", n_SEACells=k, use_gpu=False, verbose=False)
    cpu.construct_kernel_matrix()
    cpu.initialize()
    arch = np.asarray(cpu.archetypes)
    A0 = np.asarray(cpu.A0)
    M_host, K_host, Mnorm2 = cpu.kernel_matrix, cpu.K, cpu._Mnorm2
    rss_cpu, lab_cpu = run_steps(cpu, STEPS)

    # ---- GPU: inject the SAME kernel + SAME init ----
    gpu = SEACellsModel(a.copy(), build_kernel_on="X_svd", n_SEACells=k, use_gpu=True, verbose=False)
    gpu.kernel_matrix = csp.csr_matrix(M_host)
    gpu.K = csp.csr_matrix(K_host)
    gpu._Mnorm2 = Mnorm2
    gpu.initialize(initial_archetypes=arch, initial_assignments=A0)
    rss_gpu, lab_gpu = run_steps(gpu, STEPS)

    agree = float((lab_cpu == lab_gpu).mean())
    rss_gap = abs(rss_cpu[-1] - rss_gpu[-1]) / rss_cpu[-1]
    print(f"cd34 n={a.n_obs} k={k}", flush=True)
    print(f"final RSS  CPU {rss_cpu[-1]:.6f}  GPU {rss_gpu[-1]:.6f}  rel-gap {rss_gap:.2e}", flush=True)
    print(f"final metacell label agreement: {agree*100:.2f}%", flush=True)

    out = dict(n=int(a.n_obs), k=int(k), rss_cpu=rss_cpu, rss_gpu=rss_gpu,
               label_agreement=agree, rss_rel_gap=rss_gap)
    json.dump(out, open("/data1/peerd/ibrahih3/SEACells/benchmarks/speed_and_scale/cd34_convergence.json", "w"), indent=2)
    print("wrote cd34_convergence.json", flush=True)


if __name__ == "__main__":
    main()
