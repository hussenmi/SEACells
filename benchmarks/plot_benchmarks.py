import json, numpy as np, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

SC=os.path.dirname(os.path.abspath(__file__))
D=json.load(open(f"{SC}/bench_data.json"))
OUTDIR="/data1/peerd/ibrahih3/SEACells/benchmarks"; os.makedirs(OUTDIR,exist_ok=True)
BLUE="#2a78d6"; AQUA="#1baf7a"; YEL="#eda100"; RED="#e34948"; ORANGE="#eb6834"
GOOD="#006300"; SURF="#fcfcfb"; INK="#0b0b0b"; INK2="#52514e"; MUT="#898781"; GRID="#e1e0d9"
plt.rcParams.update({"font.size":9.5,"axes.grid":True,"grid.color":GRID,"grid.alpha":0.9,"axes.axisbelow":True,
    "figure.dpi":120,"savefig.bbox":"tight","axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#c3c2b7","text.color":INK,"axes.labelcolor":INK2,"xtick.color":INK2,"ytick.color":INK2,
    "figure.facecolor":"white","axes.facecolor":SURF})
def gap(bars):
    for b in bars: b.set_edgecolor("white"); b.set_linewidth(1.6)
fmtk=FuncFormatter(lambda x,_:f"{int(x/1000)}k" if x>=1000 else int(x))
fig=plt.figure(figsize=(20,9.6)); gs=fig.add_gridspec(2,4,hspace=0.52,wspace=0.34)
S=sorted(D["scaling"].values(),key=lambda r:r["n"]); gx=[r["n"] for r in S]; gy=[r["gpu_iter"] for r in S]
gpud={r["n"]:r["gpu_iter"] for r in S}

# ===== A: incremental journey (stacked components) + all-CPU reference =====
axA=fig.add_subplot(gs[0,0]); C=D["components"]; o=C["orig_gpu"]; u=C["unified"]
cstack=[BLUE,AQUA,YEL]; clab=["A-update","B-update","RSS"]
data=[[o["updateA"],o["updateB"],o["rss"]],
      [u["updateA"],u["updateB_naive"],o["rss"]],
      [u["updateA"],u["updateB_naive"],u["rss"]],
      [u["updateA"],u["updateB_incr"],u["rss"]]]
tot=[sum(d) for d in data]; xlab=["original\ngpu.py","+ resident\n(no K\nre-upload)","+ GPU RSS\n(no n×n)","+ incremental\nB-update"]; xp=np.arange(4)
for i in range(3):
    h=[d[i] for d in data]; b0=[sum(d[:i]) for d in data]
    bb=axA.bar(xp,h,0.68,bottom=b0,color=cstack[i],label=clab[i]); gap(bb)
    for x,hh,bb0 in zip(xp,h,b0):
        if hh>0.3: axA.text(x,bb0+hh/2,f"{hh:.2f}",ha="center",va="center",fontsize=7,color="white",fontweight="bold")
for x,t in zip(xp,tot): axA.text(x,t+0.05,f"{t:.2f}s\n{tot[0]/t:.1f}×",ha="center",va="bottom",fontsize=8.5,fontweight="bold")
cpu15=D["scaling_cpu_ext"]["15000"]["iter"]
axA.axhline(cpu15,ls=(0,(4,3)),color=RED,lw=1.4)
axA.text(0.02,cpu15+0.05,f"all-CPU {cpu15:.1f}s/it  (gap explodes at scale → C, D)",color=RED,fontsize=6.9,va="bottom",ha="left")
axA.set_xticks(xp); axA.set_xticklabels(xlab,fontsize=7.2); axA.set_ylabel("time per iteration (s)"); axA.set_ylim(0,max(tot[0],cpu15)*1.16)
axA.legend(fontsize=7.2,loc="center right",framealpha=0.95)
axA.set_title(f"A. Incremental GPU optimizations\n{C['n']//1000}k cells, {C['k']} metacells, per iteration",fontweight="bold",fontsize=10.2)

# ===== B: B-update micro-ladder =====
axB=fig.add_subplot(gs[0,1]); L=D["ladder"]; tm=[s["per_iter_s"] for s in L["steps"]]; b0=tm[0]
short=["V0\nrecompute\nK·B each step","V1\nreuse & patch\nK·B","V2\nupdate in place\n(no big matrix)","V3\ndouble precision\n(no re-sync)"]
cols=[MUT,"#b9b9b3",AQUA,BLUE]
bars=axB.bar(range(4),tm,color=cols,width=0.62); gap(bars)
for bar,t in zip(bars,tm): axB.text(bar.get_x()+bar.get_width()/2,t,f"{t:.1f}s\n{b0/t:.1f}×",ha="center",va="bottom",fontsize=8.5,fontweight="bold")
axB.set_xticks(range(4)); axB.set_xticklabels(short,fontsize=6.9); axB.set_ylabel("time per iteration (s)"); axB.set_ylim(0,b0*1.30)
axB.set_title(f"B. Speeding up the B-update\n{L['n']//1000}k cells, {L['k']} metacells, per iteration",fontweight="bold",fontsize=10.2)
axB.text(0.96,0.97,"each step reuses more work\nfrom the last (the B-update\ncolumn of A, at larger k)",transform=axB.transAxes,ha="right",va="top",fontsize=6.9,color=MUT)

# ===== C: full-fit time & feasibility (~50 iterations) =====
axC=fig.add_subplot(gs[0,2]); NIT=50
gyf=[NIT*v for v in gy]
cpu=sorted([(r["n"],r["cpu_iter"]) for r in S if "cpu_iter" in r]+[(15000,cpu15)]); cx=[a for a,_ in cpu]; cyf=[NIT*b for _,b in cpu]
so=D["scaling_orig"]; ox=sorted(int(k) for k in so if so[k].get("iter")); oyf=[NIT*so[str(x)]["iter"] for x in ox]
pcx=[15000,30000,60000,100000]; pcy=[NIT*cpu15*(n/15000)**3 for n in pcx]  # CPU ~n^3 projection
axC.axhspan(3600,1e6,color=RED,alpha=0.05)  # "impractical" (> 1 hour) band
axC.plot(gx,gyf,"-^",color=BLUE,lw=2.4,ms=6,label="unified GPU",zorder=5)
axC.plot(cx,cyf,"-o",color=RED,lw=2,ms=6,label="unified CPU")
axC.plot(pcx,pcy,":",color=RED,lw=1.6,alpha=0.6)
axC.plot(ox,oyf,"--s",color=ORANGE,lw=2,ms=6,label="original gpu.py")
wy=oyf[-1]*(60000/ox[-1])**2; axC.plot([60000],[wy],"x",color=ORANGE,ms=13,mew=3); axC.annotate(" ✕ OOM",(60000,wy),fontsize=7.3,color=ORANGE,va="center",fontweight="bold")
for yv in (3600,86400):  # shade/reference for hour & day handled by ticks below
    axC.axhline(yv,ls=":",color=MUT,lw=1)
axC.set_xscale("log"); axC.set_yscale("log"); axC.set_xlabel("cells (n)"); axC.set_ylabel("full-fit wall-clock time")
axC.set_ylim(1.5,2.2e5); axC.legend(fontsize=7.2,loc="upper left",framealpha=0.95)
# y-axis in human time units (no mental 10^x -> minutes conversion)
tvals=[1,10,60,600,3600,86400]; tlab=["1 s","10 s","1 min","10 min","1 hour","1 day"]
axC.set_yticks(tvals); axC.set_yticklabels(tlab,fontsize=7.6); axC.minorticks_off()
axC.set_title("C. Full-fit time & feasibility",fontweight="bold",fontsize=10.2)
# annotate the key GPU point directly
g100f=NIT*gpud[100000]
axC.annotate(f"100k in\n{g100f/60:.0f} min",(100000,g100f),textcoords="offset points",xytext=(-6,10),fontsize=7.2,color=BLUE,fontweight="bold",ha="right")
axC.text(0.97,0.03,"only the GPU stays\npractical at scale",transform=axC.transAxes,ha="right",va="bottom",fontsize=7.3,color=GOOD,fontweight="bold")
axC.xaxis.set_major_formatter(fmtk)

# ===== D: speedup bar vs original gpu.py (grows, then OOM) =====
axD=fig.add_subplot(gs[0,3])
sizes=[700,2638,6881,15000,30000]; spv=[so[str(n)]["iter"]/gpud[n] for n in sizes]; x=np.arange(len(sizes))
bars=axD.bar(x,spv,color=BLUE,width=0.66); gap(bars)
for b,s in zip(bars,spv): axD.text(b.get_x()+b.get_width()/2,b.get_height(),(f"{s:.0f}×" if s>=3 else f"{s:.1f}×"),ha="center",va="bottom",fontsize=8.5,fontweight="bold")
xo=len(sizes); ytop=max(spv)*1.18
gb=axD.bar(xo,ytop,0.66,color=ORANGE,alpha=0.16,hatch="//",edgecolor=ORANGE);
axD.text(xo,ytop*0.5,"✕\nOOM",ha="center",va="center",color=ORANGE,fontweight="bold",fontsize=9.5)
axD.set_xticks(list(x)+[xo]); axD.set_xticklabels([f"{n//1000}k" if n>=1000 else str(n) for n in sizes]+["≥60k"],fontsize=8)
axD.set_ylabel("× faster than original gpu.py"); axD.set_ylim(0,ytop*1.12); axD.set_xlabel("cells (n)")
axD.set_title("D. Speedup vs original gpu.py",fontweight="bold",fontsize=10.2)
axD.text(0.03,0.97,"we pull further ahead as n\ngrows, then the original\ncan't run at all",transform=axD.transAxes,va="top",fontsize=7.2,color=INK2)

# ===== E: GPU memory =====
axE=fig.add_subplot(gs[1,0]); mx=[r["n"] for r in S]; my=[r["gpu_mem_gb"] for r in S]
axE.plot(mx,my,"-o",color=BLUE,lw=2,ms=6)
for xx,yy in zip(mx,my):
    if xx in (700,30000,100000): axE.annotate(f"{yy:.1f} GB",(xx,yy),textcoords="offset points",xytext=(0,8),fontsize=8,ha="center",color=INK2)
axE.axhline(80,ls="--",color=MUT,lw=1); axE.text(mx[0],82,"A100 (80 GB)",fontsize=8,color=MUT)
axE.set_xscale("log"); axE.set_xlabel("cells (n)"); axE.set_ylabel("peak GPU mem (GB)"); axE.set_ylim(0,90)
axE.set_title("E. GPU memory footprint",fontweight="bold",fontsize=10.2); axE.xaxis.set_major_formatter(fmtk)

# ===== F: full-run breakdown =====
axF=fig.add_subplot(gs[1,1]); ST=D["stage"]; nfit=30
def stk(d): return [d["kernel"],d["init"],d["iter"]*nfit]
labels=["kernel","init","%d FW iters"%nfit]; cols3=[BLUE,AQUA,YEL]; ov=stk(ST["cpu"]); nv=stk(ST["gpu"])
for i in range(3):
    b1=axF.bar(0,ov[i],0.55,bottom=sum(ov[:i]),color=cols3[i],label=labels[i]); gap(b1)
    b2=axF.bar(1,nv[i],0.55,bottom=sum(nv[:i]),color=cols3[i]); gap(b2)
axF.text(0,sum(ov),f"{sum(ov):.0f}s",ha="center",va="bottom",fontweight="bold"); axF.text(1,sum(nv),f"{sum(nv):.1f}s",ha="center",va="bottom",fontweight="bold")
axF.set_xticks([0,1]); axF.set_xticklabels(["unified\nCPU","unified\nGPU"]); axF.set_ylabel("time (s)"); axF.set_ylim(0,sum(ov)*1.2)
axF.legend(fontsize=7.6,loc="upper right",framealpha=0.95)
axF.set_title(f"F. Full-run breakdown  (cd34, {nfit} iters)",fontweight="bold",fontsize=10.2)
axF.text(0.74,0.42,f"{sum(ov)/sum(nv):.0f}× faster\nend-to-end",transform=axF.transAxes,ha="center",fontsize=9.5,fontweight="bold",color=GOOD)

# ===== G: one-time stages =====
axG=fig.add_subplot(gs[1,2])
kc,ic=ST["cpu"]["kernel"],ST["cpu"]["init"]; kg,ig=ST["gpu"]["kernel"],ST["gpu"]["init"]; xx=np.arange(2); w=0.36
b1=axG.bar(xx-w/2,[kc,ic],w,color=RED,label="unified CPU"); b2=axG.bar(xx+w/2,[kg,ig],w,color=BLUE,label="unified GPU"); gap(b1); gap(b2)
for xi,(cv,gv) in zip(xx,[(kc,kg),(ic,ig)]):
    axG.text(xi-w/2,cv,f"{cv:.2f}s",ha="center",va="bottom",fontsize=8,color=INK2); axG.text(xi+w/2,gv,f"{gv:.2f}s",ha="center",va="bottom",fontsize=8,color=INK2)
    axG.text(xi,max(cv,gv)*1.16,f"{cv/gv:.1f}×",ha="center",fontsize=9,fontweight="bold",color=GOOD)
axG.set_xticks(xx); axG.set_xticklabels(["kernel build","init (greedy)"]); axG.set_ylabel("time (s)"); axG.legend(fontsize=8,loc="upper left"); axG.set_ylim(0,max(kc,ic)*1.4)
axG.set_title("G. One-time stages (also improved)",fontweight="bold",fontsize=10.2)

# ===== H: correctness + scaling summary =====
axH=fig.add_subplot(gs[1,3]); axH.axis("off"); g100=gpud[100000]; mem=C["rss_mem_gb"]
txt=[r"$\bf{Correctness\ preserved}$","",
 "unified CPU = legacy       |Δ|<1e-10",
 "incremental = naive        |Δ|=2.8e-14",
 "GPU = CPU (shared kernel)  100% labels",
 "new kNN vs old kernel      purity .828=.828",
 "GPU run-to-run (real)      deterministic","",
 r"$\bf{Original\ gpu.py\ doesn't\ scale}$","",
 "full n×n RSS on CPU each iter:",
 f"  {mem['30000']:.0f}GB@30k, {mem['60000']:.0f}GB@60k, {mem['100000']:.0f}GB@100k",
 f"  17s/it @30k, then OOMs ≥~60k","",
 r"$\bf{Ours}$","",
 f"100k cells: {g100:.0f}s/it, {[r['gpu_mem_gb'] for r in S if r['n']==100000][0]:.1f}GB, ~10min fit",
 "whole pipeline GPU-resident; cuML kNN;",
 "O(n·s) RSS; incremental float64 B-update"]
axH.text(0.0,1.0,"\n".join(txt),transform=axH.transAxes,va="top",ha="left",fontsize=8.1,family="monospace",color=INK)

fig.suptitle("SEACells GPU optimization: where the speed comes from, and correctness",fontsize=15,fontweight="bold",y=1.0)
fig.savefig(f"{OUTDIR}/seacells_gpu_benchmark.png",dpi=150); fig.savefig(f"{OUTDIR}/seacells_gpu_benchmark.pdf")
import shutil; shutil.copy(f"{SC}/bench_data.json",f"{OUTDIR}/bench_data.json")
print("saved")
