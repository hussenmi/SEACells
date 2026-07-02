import numpy as np, scanpy as sc, sys, time, json, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0,"/data1/peerd/ibrahih3/SEACells")
from SEACells.model import SEACellsModel
import cupy as cp, cupyx.scipy.sparse as csp
def sync(): cp.cuda.Stream.null.synchronize()
JF=os.path.join(os.path.dirname(os.path.abspath(__file__)),"bench_data.json")
OUT=json.load(open(JF)) if os.path.exists(JF) else {}
OUT.setdefault("scaling",{})
def save(): json.dump(OUT,open(JF,"w"),indent=2)
def synth(n,d=50,seed=0):
    nb=max(10,n//2000); rng=np.random.RandomState(seed)
    X=(rng.normal(0,10,(nb,d))[rng.randint(0,nb,n)]+rng.normal(0,1.5,(n,d))).astype(np.float32)
    ad=sc.AnnData(np.zeros((n,2),dtype=np.float32)); ad.obsm["X_pca"]=X; return ad
def fixed_init(n,k,seed=1):
    rng=np.random.RandomState(seed); arch=rng.choice(n,k,replace=False)
    A0=rng.random((k,n)).astype(np.float32); A0/=A0.sum(0); return arch,A0
def per_iter(m,arch,A0,steps=4):
    m.initialize(initial_archetypes=arch,initial_assignments=A0)
    if m.use_gpu: sync()
    t=time.time()
    for _ in range(steps): m.step()
    if m.use_gpu: sync()
    return (time.time()-t)/steps
# warmup: compile all cupy/cuml/sparse kernels on tiny data
_w=synth(600); mw=SEACellsModel(_w,"X_pca",8,use_gpu=True,verbose=False,dtype=np.float32)
mw.construct_kernel_matrix(); a,b=fixed_init(600,8); mw.initialize(initial_archetypes=a,initial_assignments=b); mw.step(); sync()
print("warmup done",flush=True)

real=[("pbmc68k",700,"data/pbmc68k_reduced.h5ad","X_pca"),
      ("pbmc3k",2638,"data/pbmc3k_processed.h5ad","X_pca"),
      ("cd34",6881,"data/cd34_multiome_atac.h5ad","X_svd")]
syn=[("syn15k",15000),("syn30k",30000),("syn60k",60000),("syn100k",100000)]
for name,n,path,key in real:
    if name in OUT["scaling"]: continue
    ad=sc.read(path); k=max(5,n//75); arch,A0=fixed_init(n,k); row={"n":n,"k":k}
    mg=SEACellsModel(ad.copy(),key,k,use_gpu=True,verbose=False,dtype=np.float32)
    t=time.time(); mg.construct_kernel_matrix(); sync(); row["gpu_kernel"]=time.time()-t
    row["gpu_iter"]=per_iter(mg,arch,A0); free,total=cp.cuda.runtime.memGetInfo(); row["gpu_mem_gb"]=(total-free)/1e9
    mc=SEACellsModel(ad.copy(),key,k,use_gpu=False,verbose=False,dtype=np.float32)
    t=time.time(); mc.construct_kernel_matrix(); row["cpu_kernel"]=time.time()-t
    row["cpu_iter"]=per_iter(mc,arch,A0)
    OUT["scaling"][name]=row; save(); print("saved",name,flush=True)
for name,n in syn:
    if name in OUT["scaling"]: continue
    ad=synth(n); k=n//75; arch,A0=fixed_init(n,k); row={"n":n,"k":k}
    mg=SEACellsModel(ad,"X_pca",k,use_gpu=True,verbose=False,dtype=np.float32)
    t=time.time(); mg.construct_kernel_matrix(); sync(); row["gpu_kernel"]=time.time()-t
    steps=3 if n>=60000 else 4
    row["gpu_iter"]=per_iter(mg,arch,A0,steps); free,total=cp.cuda.runtime.memGetInfo(); row["gpu_mem_gb"]=(total-free)/1e9
    OUT["scaling"][name]=row; save(); print("saved",name,flush=True)
# stage breakdown cd34 (new CPU vs GPU)
if "stage" not in OUT:
    ad=sc.read("data/cd34_multiome_atac.h5ad"); n=6881; k=n//75; arch,A0=fixed_init(n,k)
    mg=SEACellsModel(ad.copy(),"X_svd",k,use_gpu=True,verbose=False,dtype=np.float32)
    t=time.time(); mg.construct_kernel_matrix(); sync(); gk=time.time()-t
    t=time.time(); mg.initialize(initial_archetypes=arch,initial_assignments=A0); sync(); gi=time.time()-t
    gf=per_iter(mg,arch,A0)
    mc=SEACellsModel(ad.copy(),"X_svd",k,use_gpu=False,verbose=False,dtype=np.float32)
    t=time.time(); mc.construct_kernel_matrix(); ck=time.time()-t
    t=time.time(); mc.initialize(initial_archetypes=arch,initial_assignments=A0); ci=time.time()-t
    cf=per_iter(mc,arch,A0)
    OUT["stage"]={"n":n,"k":k,"gpu":{"kernel":gk,"init":gi,"iter":gf},"cpu":{"kernel":ck,"init":ci,"iter":cf}}
    save(); print("saved stage",flush=True)
print("ALLDONE",flush=True)
