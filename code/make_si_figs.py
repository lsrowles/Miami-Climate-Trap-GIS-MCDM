import numpy as np, csv, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import sys
R = sys.argv[1] if len(sys.argv) > 1 else "../results/"; O = sys.argv[2] if len(sys.argv) > 2 else "../figures_si/"
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Liberation Sans","Arial","DejaVu Sans"],"font.size":8.5,"axes.linewidth":0.7,
 "axes.labelsize":9.5,"axes.labelweight":"bold","pdf.fonttype":42,"xtick.direction":"inout","ytick.direction":"inout","xtick.major.size":5,"ytick.major.size":5})
OI=np.array([[0,0,0],[230,159,0],[86,180,233],[0,158,115],[240,228,66],[0,114,178],[213,94,0],[204,121,167]])/255
def ticks(ax):
    ax.tick_params(top=True,right=True,labeltop=False,labelright=False)
# Fig S2: trap vs sea level, elevation-error range, and distributions
rows=list(csv.DictReader(open(R+"r2/TableS10_trap_vs_level.csv")))
lv=[float(r["sea_level_ft_above_MHHW"]) for r in rows]; tr=[float(r["trap_km2"]) for r in rows]
e=list(csv.DictReader(open(R+"r2/TableS13_elevation_error.csv")))
def get(case,typ,val):
    for r in e:
        if r["case"]==case and r["error_type"]==typ and abs(float(r["sigma_or_offset_m"])-val)<1e-9: return float(r["trap_mean_km2"])
print(set(r["error_type"] for r in e))
fig,axs=plt.subplots(1,2,figsize=(6.5,2.9),gridspec_kw=dict(width_ratios=[1,1.15]))
ax=axs[0]
ax.plot(lv,tr,"-o",color=OI[5],ms=3.5,lw=1.4,label="Mapped depth grids")
for ft,case in [(1,"1-ft"),(2,"2-ft"),(3,"3-ft")]:
    sys_t=[r for r in e if r["case"].startswith(case) and "systematic" in r["error_type"]]
    vals=sorted(float(r["trap_mean_km2"]) for r in sys_t)
    if vals: ax.vlines(ft,vals[0],vals[-1],color=OI[6],lw=2.2,label="Systematic offset of $\\pm$0.10 m" if ft==1 else None)
ax.axvline(2,color="#4d4d4d",ls="--",lw=1.0,ymax=0.72)
ax.set_xlabel("Sea level above MHHW (ft)"); ax.set_ylabel("Climate Trap area (km$^2$)")
ax.set_xlim(0,5); ax.set_ylim(0,85); ax.legend(frameon=False,loc="upper left",fontsize=8,bbox_to_anchor=(0.0,1.0))
ax.text(0.97,0.04,"(a)",transform=ax.transAxes,ha="right",va="bottom",fontweight="bold",fontsize=13); ticks(ax)
ax=axs[1]
mc=np.load(R+"mc_draws.npz"); cb=np.load(R+"r2/comb_draws.npz")
data=[mc["areaL"],mc["areaG"],cb["1-ft"],cb["2-ft"],cb["3-ft"]]
lab=["High area\nDirichlet","High area\nuniform","Trap 1 ft","Trap 2 ft","Trap 3 ft"]
bp=ax.boxplot(data,whis=(5,95),showfliers=False,patch_artist=True,widths=0.55,capprops=dict(lw=0.9),whiskerprops=dict(lw=0.9),medianprops=dict(color="k",lw=1.2))
for b,c in zip(bp["boxes"],[OI[5],OI[5],OI[6],OI[6],OI[6]]): b.set(facecolor=c,alpha=0.55,lw=0.7)
ax.set_yscale("log"); ax.set_xticklabels(lab,fontsize=7.5); ax.set_ylabel("Area (km$^2$)")
ax.text(0.97,0.04,"(b)",transform=ax.transAxes,ha="right",va="bottom",fontweight="bold",fontsize=13); ticks(ax)
fig.subplots_adjust(left=0.085,right=0.99,top=0.97,bottom=0.17,wspace=0.28)
fig.savefig(O+"FigureS2_uncertainty.png",dpi=600,facecolor="w"); fig.savefig(O+"FigureS2_uncertainty.pdf",facecolor="w"); plt.close(fig)
# Fig S3: trap probability map
d=np.load(R+"figdata.npz"); t=np.load(R+"r2/trap_prob.npz")
terr=d["terr"]; H,W=terr.shape
img=np.full((H,W),np.nan,np.float32)
r=t["r"]//2; c=t["c"]//2; p=t["p"].astype(np.float32)
ok=(r<H)&(c<W)
np.maximum.at(np.nan_to_num(img,nan=0.0),(r[ok],c[ok]),p[ok]) if False else None
img0=np.zeros((H,W),np.float32); np.maximum.at(img0,(r[ok],c[ok]),p[ok]); img0[img0==0]=np.nan
x,y=d["x"]/1000,d["y"]/1000; ext=[x[0]-0.01,x[-1]+0.01,y[-1]-0.01,y[0]+0.01]
# zoom to the coastal strip holding the trap
rr,cc=np.where(~np.isnan(img0)); r0,r1=max(rr.min()-60,0),min(rr.max()+60,H); c0,c1=max(cc.min()-60,0),min(cc.max()+60,W)
# dilate for visibility
from scipy.ndimage import maximum_filter
im=np.fmax(img0,0); im=maximum_filter(np.nan_to_num(img0,nan=0),size=3); im=np.where(im>0,im,np.nan)
fig,ax=plt.subplots(figsize=(4.6,5.0))
ax.imshow(np.where(terr[r0:r1,c0:c1]>0,0.85,np.nan),extent=[x[c0]-0.01,x[c1-1]+0.01,y[r1-1]-0.01,y[r0]+0.01],cmap=ListedColormap([[0.85,0.85,0.85]]),vmin=0,vmax=1,origin="upper",interpolation="nearest")
pc=ax.imshow(im[r0:r1,c0:c1],extent=[x[c0]-0.01,x[c1-1]+0.01,y[r1-1]-0.01,y[r0]+0.01],cmap="magma_r",vmin=0,vmax=1,origin="upper",interpolation="nearest")
ax.set_aspect("equal"); ax.set_xlabel("Easting (km)"); ax.set_ylabel("Northing (km)"); ticks(ax)
xl,yl=ax.get_xlim(),ax.get_ylim()
bx,by=xl[0]+0.06*(xl[1]-xl[0]),yl[0]+0.14*(yl[1]-yl[0])
ax.plot([bx,bx+5],[by,by],color="k",lw=2.2,solid_capstyle="butt",zorder=5); ax.text(bx+2.5,by+0.012*(yl[1]-yl[0]),"5 km",ha="center",va="bottom",fontsize=9,fontweight="bold",zorder=5)
nx,ny=xl[0]+0.09*(xl[1]-xl[0]),yl[1]-0.20*(yl[1]-yl[0])
ax.annotate("",xy=(nx,ny+0.09*(yl[1]-yl[0])),xytext=(nx,ny),arrowprops=dict(arrowstyle="-|>",color="k",lw=1.6),zorder=5); ax.text(nx,ny+0.10*(yl[1]-yl[0]),"N",ha="center",va="bottom",fontsize=10,fontweight="bold",zorder=5)
cax=ax.inset_axes([0.52,0.06,0.42,0.025]); cb_=fig.colorbar(pc,cax=cax,orientation="horizontal",ticks=[0,0.5,1])
cb_.set_label("Probability of Climate Trap (2 ft)",fontsize=8.5,fontweight="bold"); cb_.ax.xaxis.set_label_position("top"); cb_.ax.tick_params(direction="inout",length=5)
fig.subplots_adjust(left=0.16,right=0.97,top=0.98,bottom=0.09)
fig.savefig(O+"FigureS3_trap_probability.png",dpi=600,facecolor="w"); fig.savefig(O+"FigureS3_trap_probability.pdf",facecolor="w"); plt.close(fig)
print("ok")
