import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.size":8.5,"font.family":"DejaVu Sans"})
fig,ax=plt.subplots(figsize=(7.2,3.1)); ax.set_xlim(0,100); ax.set_ylim(-6,50); ax.axis("off")
def box(x,y,w,h,t,fc="#f4f4f4",ec="#444",fs=8.5):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.25,rounding_size=1",fc=fc,ec=ec,lw=1)); ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs)
def arr(p,q,ls="-",c="#222"):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle="-|>",mutation_scale=9,lw=1.1,ls=ls,color=c))
ys=[26,14,2]; names=["Client 1","Client 2","Client 10"]
for y,nm in zip(ys,names):
    box(1,y,15,8,f"{nm}\nlocal data $D_k$"); box(22,y,26,8,"DP-SGD (Opacus)\nclip $C$, noise $\\sigma C$"); box(54,y,16,8,"Top-$K$ 10%\nsparse update")
    arr((16.4,y+4),(21.6,y+4)); arr((48.4,y+4),(53.6,y+4)); arr((70.4,y+4),(79.6,19+(y-14)*0.3),c="#0b5394")
box(80,12,19,14,"Flower server\nweighted-mean\naggregation",fc="#e8f0fb")
box(22,41,26,6,"Offline RDP search\n$\\sigma^\\star$ once per run",fc="#e6f4ea",ec="#2e7d32",fs=8)
ax.plot([35,35],[41,35],ls="--",c="#2e7d32",lw=1.1); arr((35,35.6),(35,34.4),ls="--",c="#2e7d32")
ax.text(37,38,"precomputed $\\sigma^\\star$, shared by all clients",fontsize=7.5,color="#2e7d32",va="center")
ax.text(89.5,29,"uplink:\nsparse noisy\nupdates",fontsize=7.5,color="#0b5394",ha="center",va="bottom")
ax.plot([89.5,89.5],[12,-3],ls="--",c="#777",lw=1.1); ax.plot([89.5,8.5],[-3,-3],ls="--",c="#777",lw=1.1); arr((8.5,-3),(8.5,1.6),ls="--",c="#777")
ax.text(50,-4.6,"downlink: global model to every client (dashed gray)",fontsize=7.5,color="#555",ha="center")
ax.text(1,46,"3 of 10 clients drawn",fontsize=7.5,color="#555")
plt.tight_layout(pad=0.2); plt.savefig("figs/f1_pipeline.pdf"); plt.savefig("f1_prev.png",dpi=110)
