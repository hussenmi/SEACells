"""Figure: effect of #1 (K resident on GPU) and #2 (RSS reduced-form). No B-updates.

  A. Time per iteration at 15k: original (RSS on CPU) -> K resident (#1) -> reduced RSS (#2).
  B. Fitting time vs the CPU version: CPU always finishes (not GPU-memory bound) but is very
     slow at scale; the GPU version stays fast.  (this is the TIME comparison)
  C. Memory vs the original gpu.py dense n x n reconstruction: it exceeds GPU memory at scale,
     the reduced form does not.  (this is the MEMORY comparison)
  D. End-to-end run on cd34.

Measured: residency_rss.json / rss_impact.json (fresh, real kernels); real_scaling + stage from bench_data.json.
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

SC = os.path.dirname(os.path.abspath(__file__))
RR = {r["label"]: r for r in json.load(open(f"{SC}/residency_rss.json"))}
RI = {r["label"]: r for r in json.load(open(f"{SC}/rss_impact.json"))}
BD = json.load(open(f"{SC}/scaling_data.json"))   # real_scaling + cd34 stage
CV = json.load(open(f"{SC}/cd34_convergence.json"))

BLUE = "#2a78d6"; AQUA = "#1baf7a"; YEL = "#eda100"; RED = "#e34948"; ORANGE = "#eb6834"
GOOD = "#006300"; SURF = "#fcfcfb"; INK = "#0b0b0b"; INK2 = "#52514e"; MUT = "#898781"; GRID = "#e1e0d9"
plt.rcParams.update({
    "font.size": 10, "axes.grid": True, "grid.color": GRID, "grid.alpha": 0.9,
    "axes.axisbelow": True, "figure.dpi": 130, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7",
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "figure.facecolor": "white", "axes.facecolor": SURF})


def gap(bars):
    for b in bars:
        b.set_edgecolor("white"); b.set_linewidth(1.6)


fmtk = FuncFormatter(lambda x, _: (f"{x/1e6:.0f}M" if x >= 1e6 else f"{x/1e3:.0f}k" if x >= 1e3 else f"{x:.0f}"))
fig, axes = plt.subplots(2, 3, figsize=(19.8, 10.4))
fig.subplots_adjust(hspace=0.36, wspace=0.26, top=0.90, bottom=0.085, left=0.055, right=0.98)
axA, axB, axC = axes[0, 0], axes[0, 1], axes[0, 2]
axD, axE, axF = axes[1, 0], axes[1, 1], axes[1, 2]

RS = sorted(BD["real_scaling"], key=lambda r: r["n"])
rn = np.array([r["n"] for r in RS])
XT = list(rn)                                   # actual dataset sizes: 6881 / 27606 / 77146 / 208506
XTL = ["6.9k", "28k", "77k", "208k"]            # tick labels (matches XT order)
NIT = 30

# ================= A. Time per iteration (15k) =================
r15 = RR["GSE_15000"]
compute = r15["t_A"] + r15["t_Bnaive"]
data = [[compute, r15["t_rss_cpu"]],                 # original: RSS on CPU
        [compute, RI["GSE_15000"]["rss_old_s"]],     # + K resident (#1): RSS on GPU
        [compute, r15["t_rss_new"]]]                 # + reduced RSS (#2)
tot = [sum(d) for d in data]
cols = [BLUE, YEL]; clab = ["Frank-Wolfe compute (GPU)", "RSS"]
xp = np.arange(3)
xlab = ["original\n(K on host)", "K resident\n(#1)", "reduced RSS\n(#2)"]
for i in range(2):
    h = [d[i] for d in data]; b0 = [sum(d[:i]) for d in data]
    bb = axA.bar(xp, h, 0.62, bottom=b0, color=cols[i], label=clab[i]); gap(bb)
for x, t in zip(xp, tot):
    lab = f"{t:.1f} s" if t >= 1 else f"{t*1000:.0f} ms"
    axA.text(x, t + 0.18, lab, ha="center", va="bottom", fontsize=9.5, fontweight="bold")
axA.annotate("", xy=(1, tot[1] + 1.4), xytext=(0.5, tot[0] * 0.6),
             arrowprops=dict(arrowstyle="->", color=GOOD, lw=1.8))
axA.text(0.60, tot[0] * 0.6, f"{tot[0]/tot[1]:.0f}x faster\n(K on GPU, so\nRSS runs on GPU)",
         color=GOOD, fontsize=9, fontweight="bold", va="center")
axA.set_xticks(xp); axA.set_xticklabels(xlab, fontsize=9)
axA.set_ylabel("time per iteration (s)"); axA.set_ylim(0, tot[0] * 1.16)
axA.legend(fontsize=8.6, loc="upper right", framealpha=0.96)
axA.set_title("A. Time per iteration (15k cells)", fontweight="bold", fontsize=11)
axA.text(0.5, -0.15, "K on the host forces the RSS onto the CPU. residency (#1) puts K on the GPU so the RSS runs there too.",
         transform=axA.transAxes, ha="center", fontsize=8, color=MUT, style="italic")

# ================= B. Fitting time vs the CPU version =================
gpu_fit = NIT * np.array([r["gpu_iter"] for r in RS])
cpu_fit = NIT * np.array([r["cpu_iter"] for r in RS])
axB.axhspan(3600, 1e7, color=RED, alpha=0.06)
axB.plot(rn, cpu_fit, "-o", color=RED, lw=2.2, ms=7, label="CPU")
axB.plot(rn, gpu_fit, "-^", color=BLUE, lw=2.4, ms=8, label="GPU (new)", zorder=5)
axB.annotate("15 hr", (rn[-1], cpu_fit[-1]), textcoords="offset points", xytext=(-4, 6),
             ha="right", fontsize=8.8, fontweight="bold", color=RED)
axB.annotate("24 min", (rn[-1], gpu_fit[-1]), textcoords="offset points", xytext=(-4, -14),
             ha="right", fontsize=8.8, fontweight="bold", color=BLUE)
axB.text(0.03, 0.97, f"{cpu_fit[-1]/gpu_fit[-1]:.0f}x faster at 208k", transform=axB.transAxes,
         va="top", ha="left", fontsize=9, fontweight="bold", color=GOOD)
axB.set_xscale("log"); axB.set_yscale("log")
axB.set_xlim(5e3, 3.0e5); axB.set_ylim(4, 1.2e5)
axB.set_xlabel("cells (n)"); axB.set_ylabel("time to fit (30 iterations)")
tvals = [1, 10, 60, 600, 3600, 86400]; tlab = ["1 s", "10 s", "1 min", "10 min", "1 hr", "1 day"]
axB.set_yticks(tvals); axB.set_yticklabels(tlab, fontsize=8.5); axB.minorticks_off()
axB.xaxis.set_major_formatter(fmtk)   # continuous log axis: 10k, 100k
for x, y, lab in zip(XT, gpu_fit, XTL):   # actual cell count at each measured point
    axB.annotate(lab, (x, y), textcoords="offset points", xytext=(0, 9), ha="center",
                 fontsize=7.6, color=INK2, fontweight="bold")
axB.legend(fontsize=9, loc="lower right", framealpha=0.96)
axB.set_title("B. Fitting time, GPU vs CPU", fontweight="bold", fontsize=11)
axB.text(0.5, -0.15, "the CPU version always finishes (it is not limited by GPU memory), but is impractically slow on large data.",
         transform=axB.transAxes, ha="center", fontsize=8, color=MUT, style="italic")

# ================= C. Memory vs the original gpu.py dense n x n =================
# The dense n x n reconstruction has an EXACT size of n^2 * 4 bytes (float32); it cannot be
# "run and measured" because it OOMs at scale. Plotted at the same real dataset sizes as the
# measured GPU (new) memory, for a like-for-like comparison.
GPU = 80.0
nxn_gb = rn.astype(float) ** 2 * 4 / 1e9
axC.axhspan(GPU, 1e4, color=RED, alpha=0.07)
axC.axhline(GPU, color=RED, lw=1.3, ls=(0, (5, 3)))
axC.text(5.6e3, GPU * 1.25, "exceeds one A100 (80 GB)", color=RED, fontsize=8.6, va="bottom")
axC.plot(rn, nxn_gb, "--s", color=ORANGE, lw=2.2, ms=7, label="original gpu.py (dense n x n)")
axC.plot(rn, [r["gpu_mem_gb"] for r in RS], "-^", color=BLUE, lw=2.4, ms=8,
         label="GPU (new)", zorder=5)
for x, y in zip(rn, nxn_gb):
    lab = f"{y:.0f} GB" if y >= 1 else f"{y*1000:.0f} MB"
    axC.annotate(lab, (x, y), textcoords="offset points", xytext=(-6, 6), ha="right",
                 fontsize=7.8, color=ORANGE, fontweight="bold")
axC.annotate("10 GB", (208506, 10.417), textcoords="offset points", xytext=(2, -14),
             ha="center", fontsize=8.6, fontweight="bold", color=BLUE)
axC.set_xscale("log"); axC.set_yscale("log")
axC.set_xlim(5.5e3, 3.0e5); axC.set_ylim(0.1, 1e3)
axC.set_xlabel("cells (n)"); axC.set_ylabel("peak memory (GB)")
axC.xaxis.set_major_formatter(fmtk)   # continuous log axis: 10k, 100k
for x, y, lab in zip(XT, [r["gpu_mem_gb"] for r in RS], XTL):   # actual cell count at each point
    axC.annotate(lab, (x, y), textcoords="offset points", xytext=(0, 8), ha="center",
                 fontsize=7.6, color=INK2, fontweight="bold")
axC.legend(fontsize=8.8, loc="upper left", framealpha=0.96)
axC.set_title("C. Memory, GPU (new) vs original gpu.py", fontweight="bold", fontsize=11)
axC.text(0.5, -0.15, "the original builds an n x n reconstruction (exact size n^2 x 4 bytes); the reduced form (#2) never does.",
         transform=axC.transAxes, ha="center", fontsize=8, color=MUT, style="italic")

# ================= D. End-to-end run (cd34) =================
ST = BD["stage"]; nfit = 30


def stk(d):
    return [d["kernel"], d["init"], d["iter"] * nfit]


labels = ["kernel", "init", f"{nfit} iterations"]; cols3 = [BLUE, AQUA, YEL]
ov = stk(ST["cpu"]); nv = stk(ST["gpu"])
for i in range(3):
    b1 = axD.bar(0, ov[i], 0.55, bottom=sum(ov[:i]), color=cols3[i], label=labels[i]); gap(b1)
    b2 = axD.bar(1, nv[i], 0.55, bottom=sum(nv[:i]), color=cols3[i]); gap(b2)
axD.text(0, sum(ov), f"{sum(ov):.0f} s", ha="center", va="bottom", fontweight="bold")
axD.text(1, sum(nv), f"{sum(nv):.1f} s", ha="center", va="bottom", fontweight="bold")
axD.set_xticks([0, 1]); axD.set_xticklabels(["CPU", "GPU"]); axD.set_ylabel("time (s)")
axD.set_ylim(0, sum(ov) * 1.22)
axD.legend(fontsize=8.6, loc="upper right", framealpha=0.96)
axD.set_title(f"D. End-to-end run (cd34, {nfit} iters)", fontweight="bold", fontsize=11)
axD.text(0.72, 0.44, f"{sum(ov)/sum(nv):.0f}x faster\nend to end", transform=axD.transAxes,
         ha="center", fontsize=10, fontweight="bold", color=GOOD)

# ================= E. Same result (cd34): convergence unchanged =================
rc = CV["rss_cpu"]; rg = CV["rss_gpu"]; it = np.arange(len(rc))
axE.plot(it, rc, "-", color=RED, lw=4.5, alpha=0.45, label="CPU")
axE.plot(it, rg, "--", color=BLUE, lw=1.8, label="GPU (new)")
axE.set_xlabel("iteration"); axE.set_ylabel("RSS (reconstruction error)")
axE.legend(fontsize=9, loc="upper right", framealpha=0.96)
axE.set_title("E. Same result (cd34)", fontweight="bold", fontsize=11)
axE.text(0.5, -0.15, "same kernel and initialization: the two curves lie on top of each other.",
         transform=axE.transAxes, ha="center", fontsize=8, color=MUT, style="italic")

# ================= F. Correctness note =================
axF.axis("off")
note = (
    "Science unchanged\n\n"
    "Same math on the GPU, without the\n"
    "n x n matrix. Same optimum reached.\n\n"
    "cd34, CPU vs GPU, same kernel + init:\n"
    f"   final RSS within {CV['rss_rel_gap']:.0e}\n"
    f"   {CV['label_agreement']*100:.0f}% of metacells identical\n"
    "   (rest: boundary cells, equal RSS)"
)
axF.text(0.02, 0.92, note, transform=axF.transAxes, va="top", ha="left",
         fontsize=11, color=INK, linespacing=1.6)

fig.suptitle("GPU SEACells: K residency (#1) for speed, RSS reduced-form (#2) for scale",
             fontsize=14, fontweight="bold", y=0.965)
for ext in ("png", "pdf"):
    fig.savefig(f"{SC}/residency_rss_benchmark.{ext}")
print("wrote residency_rss_benchmark.png / .pdf")
