"""Build the figures from the archived predictions and summaries. No EEG or GPU required."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

width_mm = 183
W = width_mm / 25.4
NAVY = "#243D60"
TEAL = "#007B72"
OCHRE = "#B65324"
GRAY = "#657282"
INK = "#172D40"
GRID = "#D9E2E5"
PALE = "#EBF5F2"
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial","DejaVu Sans"],
    "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 9.5, "axes.linewidth": .55,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#A6B3BD",
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
    "xtick.major.size": 2.6, "ytick.major.size": 0, "xtick.color": INK, "ytick.color": INK,
    "axes.labelcolor": INK, "text.color": INK, "lines.linewidth": 1.6,
    "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "12jfpm",
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"
})


def rows(path):
    with (root / path).open(encoding="utf-8-sig",newline="") as src:
        return list(csv.DictReader(src))


def col(data, key, **where):
    return np.array([float(r[key]) for r in data if all(r[k]==str(v) for k,v in where.items())])


def plate(h):
    return plt.figure(figsize=(W,h))


def panel(fig, box, offset, name, title):
    ax = fig.add_axes(box)
    fig.text(offset, .952, name, fontsize=11.4, color=TEAL, fontweight="bold", va="center")
    fig.text(offset+.032, .952, title, fontsize=9.7, fontweight="bold", va="center")
    ax.set_axisbelow(True)
    ax.grid(axis="y",lw=.55,color=GRID,ls=(0,(2,2)))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x",width=.6,pad=4)
    ax.tick_params(axis="y",pad=5)
    return ax


def save(fig,name):
    fig.canvas.draw()
    for label in fig.findobj(mpl.text.Text):
        if label.get_text() and label.get_visible():
            edge = label.get_window_extent().extents
            # Only the actually drawn labels need to fit.
            if edge[2]>0 and edge[3]>0 and edge[0]<fig.bbox.width and edge[1]<fig.bbox.height:
                if min(edge[0],edge[1],fig.bbox.width-edge[2],fig.bbox.height-edge[3]) < -1:
                    print("Review possible clipped text",name,repr(label.get_text()))
    fig.savefig(dest/f"{name}.pdf",metadata={"CreationDate":None})
    fig.savefig(dest/f"{name}.svg",metadata={"Date":None})
    fig.savefig(dest/f"{name}.png",dpi=300)
    if tiff:
        fig.savefig(tiff/f"{name}.tiff",dpi=600,pil_kwargs={"compression":"tiff_lzw"})
    plt.close(fig)


def signals():
    case = rows("signal/case.csv")
    spec = rows("signal/spectra.csv")
    fig = plate(2.50)
    a = panel(fig,[.07,.225,.45,.488],.005,"a","Two windows from the same trial")
    x, y = col(case,"sample"),col(case,"eeg_rms")
    a.set(xlim=(-10,258),xticks=[0,64,128,192,256],ylim=(-4,4),yticks=[-4,-2,0,2,4],
          xlabel="Sample relative to the nominal start",ylabel="Mean EEG (RMS units)")
    a.axhline(0,color="#9AAEB5",lw=.65)
    a.plot(x,y,color=NAVY,lw=.94)
    for left,right,color in [(-8,0,OCHRE),(248,256,TEAL)]:
        a.axvspan(left,right,color=color,alpha=.15,linewidth=0)
        a.plot(x[(x>=left)&(x<=right)],y[(x>=left)&(x<=right)],color=color,lw=1.24)
    # Label the intervals in sample coordinates to preserve the visible eight-sample offset.
    trans=a.get_xaxis_transform()
    for left,h,color,txt in [(0,1.28,TEAL,"On time    0 to 255"),(-8,1.10,OCHRE,"Early    −8 to 247")]:
        a.plot([left,left,left+256,left+256],[h-.055,h,h,h-.055],lw=1.05,
               transform=trans,color=color,clip_on=False)
        a.text(120,h,txt,color=color,transform=trans,ha="center",va="center",
               fontsize=8.1,weight="bold",bbox={"facecolor":"white","edgecolor":"none","pad":1.9})
    b = panel(fig,[.63,.225,.353,.540],.564,"b","Neighboring stimulus frequencies")
    for key,c,ls,f in [("hz1175",OCHRE,"--",11.75),("hz1225",TEAL,"-",12.25)]:
        b.axvline(f,color=c,lw=.85,alpha=.68,ls=":")
        b.plot(col(spec,"hz"),col(spec,key),color=c,ls=ls,lw=1.8)
        b.text(f,1.035,f"{f:.2f} Hz",ha="right" if f<12 else "left",transform=b.get_xaxis_transform(),
               color=c,weight="bold",size=8.3)
    b.set(xlim=(9,15),xticks=range(9,16),xlabel="Frequency (Hz)",ylabel="Normalized magnitude",
          ylim=(.75,1.92),yticks=[.8,1,1.2,1.4,1.6,1.8])
    save(fig,"01_signal")


def curve(data, **where):
    offsets = sorted(set(int(r["offset"]) for r in data))
    y = [col(data,"accuracy",offset=s,**where) for s in offsets]
    assert all(len(v)>0 for v in y)
    return np.array(offsets), 100*np.array([v.mean() for v in y])


def timing(ax):
    ax.axvspan(-8,8,facecolor=PALE,zorder=-2)
    ax.axvline(0,lw=.7,ls=":",color=GRAY)
    ax.set(xlim=(-16.75,16.75),xticks=[-16,-8,0,8,16],xlabel="Window start offset (samples)")
    ax.set_xticklabels(["−16","−8","0","+8","+16"])


def legend(ax,n=2,gap=1.35):
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.026),ncol=n,borderaxespad=0,
              handlelength=1.75,handletextpad=.45,labelspacing=.42,columnspacing=gap)


def main_result():
    scores = rows("test/scores.csv")
    cca = [r for r in rows("cca/scores.csv") if r["split"]=="test"]
    fig = plate(3.14)
    a = panel(fig,[.069,.181,.469,.610],.005,"a","Accuracy by window start")
    timing(a)
    for key,c,lbl,marker,ls in [("complex_aug",TEAL,"Complex, uniform ±8","o","-"),
                                ("complex",NAVY,"Complex, no jitter","s","-"),
                                ("magnitude",OCHRE,"Magnitude, no jitter","^","--"),("cca",GRAY,"CCA","D",":")]:
        x,y = curve(cca if key=="cca" else scores,arm=key)
        a.plot(x,y,marker=marker,ms=4.45,mec="white",mew=.6,color=c,label=lbl,ls=ls,lw=1.6)
        if key=="complex":
            a.annotate(f"{y[1]:.2f}%",xy=(x[1],y[1]),xytext=(-11,28),textcoords="offset points",
                       color=c,ha="center",weight="bold",size=8,
                       arrowprops={"arrowstyle":"-","lw":.7,"color":c})
    legend(a,gap=1.1)
    a.set(ylim=(71.5,91.4),yticks=[75,80,85,90],ylabel="Accuracy (%)")
    b = panel(fig,[.659,.181,.327,.61],.591,"b","Change with uniform ±8 jitter")
    data = rows("test/contrasts.csv")
    ids = range(7,11)
    change = lambda ep: np.array([col(data,f"S{s:02}_pp",input="complex",endpoint=ep).item() for s in ids])
    aligned, shifted = change("aligned"),change("shifted")
    y=np.arange(4)[::-1]
    b.grid(False)
    b.grid(axis="x",color=GRID,lw=.55,ls=(0,(2,2)))
    b.axvline(0,color=GRAY,lw=.8)
    b.hlines(y,aligned,shifted,color="#AEBFC4",lw=1.55)
    b.scatter(aligned,y,facecolors="white",edgecolors=OCHRE,marker="s",s=22,lw=1.15,zorder=3,label="On time")
    b.scatter(shifted,y,color=TEAL,edgecolors="white",s=35,lw=.65,zorder=4,label="Shifted")
    for yy,v,u in zip(y,aligned,shifted):
        b.text(u+.36,yy,f"{u:+.2f}".replace("-","−"),ha="left",va="center",color=TEAL,weight="bold",size=8)
        if v<0:
            b.text(v,yy+.27,f"{v:.2f}".replace("-","−"),ha="center",va="bottom",color=OCHRE,size=8)
    b.set(yticks=y,yticklabels=[f"S{s:02}" for s in ids],xlim=(-4.4,8.1),
          xticks=[-4,-2,0,2,4,6,8],xlabel="Accuracy change (pp)",ylim=(-.48,3.48))
    legend(b)
    save(fig,"02_holdout")


def width():
    data = rows("sweep/summary.csv")
    fig = plate(3.26)
    a = panel(fig,[.07,.18,.423,.626],.005,"a","Average across ten held-out participants")
    a.axhline(0,color=GRAY,lw=.75)
    for ep,c,label,marker in [("shifted",TEAL,"Shifted","o"),("aligned",OCHRE,"On time","s")]:
        v = col(data,"gain_pp",endpoint=ep)
        x = col(data,"radius",endpoint=ep)
        a.plot(x,v,color=c,label=label,marker=marker,ms=4.2,lw=1.5,
               mfc=c if ep=="shifted" else "white",mew=1.05,zorder=3)
        a.errorbar(x[1:],v[1:],yerr=col(data,"sd_gain_pp",endpoint=ep)[1:],capsize=2.6,
                   color=c,fmt="none",elinewidth=.92,capthick=.92)
    a.set(xticks=[0,2,4,8,16],ylim=(-2.8,6.25),yticks=[-2,0,2,4,6],xlim=(-.6,16.6),
          ylabel="Accuracy change (pp)",xlabel="Maximum training offset (samples)")
    legend(a)
    b = panel(fig,[.628,.18,.34,.675],.557,"b","Shifted gain by participant (pp)")
    b.grid(False)
    b.spines["bottom"].set_visible(False)
    vals = np.array([col(data,f"S{i:02}_pct",endpoint="shifted") for i in range(1,11)])
    gains=vals[:,1:]-vals[:,:1]
    cmap=LinearSegmentedColormap.from_list("lag",["#F3F7F6","#C7E7E0","#68BCB1","#00635E","#173C50"])
    b.pcolormesh(np.arange(5),np.arange(11),gains,cmap=cmap,vmin=0,vmax=7,
                 edgecolors="white",linewidth=1)
    for (i,j),v in np.ndenumerate(gains):
        b.text(j+.5,i+.5,f"{v:.2f}",ha="center",va="center",size=7.8,
               color="white" if v>=4.50 else "#071C28")
    b.set(yticks=np.arange(10)+.5,yticklabels=[f"S{i:02}" for i in range(1,11)],ylim=(10,0),
          xticks=np.arange(4)+.5,xticklabels=["±2","±4","±8","±16"],xlabel="Training range (samples)")
    b.tick_params(length=0)
    save(fig,"03_width")


def phase():
    data = rows("phase/scores.csv")
    fig = plate(3.0)
    a = panel(fig,[.077,.2,.448,.592],.007,"a","Gain from jitter at each offset")
    timing(a)
    a.axhline(0,color=GRAY,lw=.65)
    for intervention,c,label,ls,marker in [("crop",TEAL,"Real crop","-","o"),("ramp",NAVY,"Phase ramp","--","s")]:
        x,y = curve(data,arm="complex_aug",intervention=intervention)
        _,control = curve(data,arm="complex",intervention=intervention)
        a.plot(x,y-control,ms=4.2,color=c,marker=marker,mfc=c if ls=="-" else "white",
               mew=.9,lw=1.45,ls=ls,label=label)
    a.set(ylim=(-1.15,8.55),yticks=[0,2,4,6,8],ylabel="Accuracy change (pp)")
    a.legend(loc="lower center",bbox_to_anchor=(.50,1.025),ncol=2,borderaxespad=0,columnspacing=1.7)
    b = panel(fig,[.647,.20,.328,.592],.566,"b","Random rotations across electrodes")
    d = rows("phase/summary.csv")
    fields = [("crop","aligned"),("shared","scrambled"),("independent","scrambled")]
    b.grid(False)
    b.grid(axis="x",ls=(0,(2,2)),lw=.55,color=GRID)
    for key,c,label,m,off in [("complex",NAVY,"No jitter","s",.145),("complex_aug",TEAL,"Uniform ±8","o",-.145)]:
        v = [100*col(d,key,intervention=it,endpoint=ep).item() for it,ep in fields]
        for i,value in enumerate(v):
            yy=2-i+off
            b.hlines(yy,50,value,color=c,lw=1.4,alpha=.55)
            b.scatter(value,yy,facecolor=c if m=="o" else "white",edgecolor=c,s=20,
                      marker=m,lw=1,zorder=3,label=label if not i else None)
            b.text(value+1.9,yy,f"{value:.1f}",color=c,size=8,va="center",ha="left",weight="bold")
    b.set(yticks=[2,1,0],yticklabels=["Intact","Shared","Separate"],xlabel="Accuracy (%)",
          ylim=(-.51,2.51),xlim=(50,100),xticks=[50,60,70,80,90,100])
    legend(b,gap=1)
    save(fig,"04_phase")


def errors():
    d = rows("cca/quality.csv")
    fig = plate(3.92)
    a = panel(fig,[.068,.545,.373,.285],.005,"a","Spectral contrast and accuracy")
    x = col(d,"snr_proxy_db")
    ca = 100*col(d,"cca_shifted")
    net = 100*col(d,"loso_complex_aug")
    a.vlines(x,ca,net,color="#A8BAC0",lw=1)
    a.scatter(x,net,color=TEAL,s=23,ec="white",lw=.5,zorder=4,label="CNN, uniform ±8")
    a.scatter(x,ca,facecolor="white",s=14,ec=NAVY,lw=.9,marker="s",zorder=3,label="CCA")
    for i,dx,dy in [(1,.33,3),(7,-.8,-23),(0,-1,9)]:
        a.text(x[i]+dx,net[i]+dy,f"S{i+1:02}",fontsize=7.9,color=INK)
    a.set(xticks=range(0,10,2),xlim=(-.45,9.3),ylim=(19,105),yticks=[20,40,60,80,100],
          ylabel="Shifted accuracy (%)",xlabel="Target-to-neighbor contrast (dB)")
    a.legend(loc="lower center",bbox_to_anchor=(.5,1.029),ncol=2,borderaxespad=0,
             handlelength=1.15,columnspacing=1.35)
    fig.text(.005,.362,"b",fontsize=11.4,color=TEAL,weight="bold",va="center")
    fig.text(.037,.362,"12.25 Hz misread as 11.75 Hz",fontsize=9.7,weight="bold",va="center")
    e=fig.add_axes([.068,.091,.373,.186])
    e.set_axisbelow(True)
    e.spines[["left","bottom"]].set_visible(False)
    e.grid(axis="x",ls=(0,(2,2)),lw=.55,color=GRID)
    b = panel(fig,[.561,.188,.349,.686],.487,"c","Errors by stimulus frequency")
    b.grid(False)
    with np.load(root/"test/predictions.npz") as p:
        meta = json.loads((root/"test/metadata.json").read_text())
        assert meta["offsets"][0]==0
        counts = np.zeros((12,12),dtype=int)
        errors = {}
        for model in ("complex","complex_aug"):
            pred = np.stack([p[f"{model}_{seed}"][1:] for seed in meta["seeds"]])
            # Acquisition order gives labels 7 and 4 for 12.25 and 11.75 Hz.
            hit = (pred[:,:,p["truth"]==7]==4).reshape(len(meta["seeds"]),8,4,-1)
            errors[model] = 100*hit.mean(axis=(0,1,3))
            if model=="complex_aug":
                for guesses in pred.reshape(-1,len(p["truth"])):
                    np.add.at(counts,(p["truth"].astype(int),guesses),1)
    yy=np.arange(4)[::-1]
    p0,p1=errors["complex"],errors["complex_aug"]
    e.hlines(yy,p0,p1,color="#94AFB4",lw=1.45)
    e.scatter(p0,yy,marker="s",facecolor="white",edgecolor=NAVY,lw=1,s=19,label="No jitter",zorder=3)
    e.scatter(p1,yy,color=TEAL,lw=.48,edgecolor="white",s=25,label="Uniform ±8",zorder=4)
    e.set(yticks=yy,yticklabels=["S07","S08","S09","S10"],ylim=(-.56,3.56),
          xlim=(0,25),xticks=range(0,26,5),xlabel="Error rate (%)")
    e.tick_params(axis="both",length=0,pad=4)
    e.legend(loc="lower center",bbox_to_anchor=(.50,1.01),ncol=2,borderaxespad=0,handlelength=1.2)
    assert np.all(counts.sum(axis=1)==5760)
    freq = rows("test/failures.csv")
    idx = col(freq,"label_0based").astype(int)
    labels = [f"{v:.2f}" for v in col(freq,"target_hz")]
    matrix = counts[idx,:][:,idx]*100/5760
    np.testing.assert_allclose(matrix.diagonal(),col(freq,"complex_aug_acc")*100)
    np.fill_diagonal(matrix,np.nan)
    palette = LinearSegmentedColormap.from_list("ink",["#F0F5F6","#ACE0D5","#268A82","#00676B","#183E5C"])
    palette.set_bad("#D2D9DE")
    m = b.pcolormesh(np.arange(13),np.arange(13),matrix,cmap=palette,edgecolors="white",
                     linewidth=.48,vmin=0,vmax=12.5)
    ticks = np.arange(12)+.5
    b.set(yticks=ticks,yticklabels=labels,xticks=ticks,xticklabels=labels,xlabel="Predicted frequency (Hz)",
          ylabel="True frequency (Hz)",ylim=(12,0))
    b.tick_params(axis="both",length=0,labelsize=7.3,pad=2.2)
    plt.setp(b.get_xticklabels(),rotation=58,ha="right",rotation_mode="anchor")
    b.spines["bottom"].set_visible(False)
    for r,c in [(6,5),(5,6)]:  # Both directions of the pair in panel b.
        b.text(c+.5,r+.49,f"{matrix[r,c]:.1f}",fontsize=7,ha="center",va="center",color="white" if matrix[r,c]>6 else INK,weight="bold")
    cb = fig.colorbar(m,cax=fig.add_axes([.927,.188,.013,.686]),ticks=[0,3,6,9,12])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7.6)
    cb.ax.set_title("%",fontsize=8,pad=3)
    save(fig,"05_errors")


def tolerance():
    d = rows("tolerance/scores.csv")
    fig = plate(2.88)
    a = panel(fig,[.07,.202,.422,.59],.005,"a","Measured accuracy at 33 start times")
    timing(a)
    for key,c,label,m in [("complex",NAVY,"No jitter","s"),("complex_aug",TEAL,"Uniform ±8","o")]:
        x,y = curve(d,arm=key)
        a.plot(x,y,color=c,label=label,lw=1.5,marker=m,ms=3.3,mec="white",mew=.4)
    a.set(ylabel="Accuracy (%)",ylim=(79.5,91),yticks=[80,82,84,86,88,90])
    legend(a)
    b = panel(fig,[.609,.202,.373,.651],.541,"b","Expected gain as timing gets less precise")
    v = rows("tolerance/summary.csv")
    s = col(v,"sigma_ms")
    b.axhline(0,color=GRAY,lw=.75)
    for sid,adj in [(7,.08),(8,0),(10,-.05),(9,-.75),(0,-1.25)]:
        y=col(v,f"subject_{sid}_delta_pp" if sid else "delta_pp")
        c={9:OCHRE,0:TEAL}.get(sid,"#A1B5BD")
        b.plot(s,y,lw=1.1 if sid else 1.95,color=c,marker={0:"o",9:"s"}.get(sid,"."),
               ms=4.4,ls="--" if sid==9 else "-",mec="white",mew=.42)
        b.plot([48,51],[y[-1],y[-1]+adj],lw=.73,color=c)
        b.text(52,y[-1]+adj,f"S{sid:02}" if sid else "Mean",va="center",
               color=c if sid in (0,9) else GRAY,fontsize=7.9,weight="bold" if sid in (0,9) else "regular")
    b.set(xlim=(-1.4,60.5),xticks=[0,8,16,24,32,40,48],ylim=(-3.9,7.2),yticks=[-4,-2,0,2,4,6],
          xlabel="Assumed timing SD before clipping (ms)",ylabel="Expected change (pp)")
    b.spines["bottom"].set_bounds(0,48)
    save(fig,"06_tolerance")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--out",type=Path,default=Path("figures"))
    p.add_argument("--tiff",type=Path,help="Directory for optional 600 dpi TIFF copies")
    opt = p.parse_args()
    root,dest,tiff = opt.results,opt.out,opt.tiff
    dest.mkdir(exist_ok=True,parents=True)
    if tiff:
        tiff.mkdir(exist_ok=True,parents=True)
    for func in (signals,main_result,width,phase,errors,tolerance):
        func()
        print("Rendered",func.__name__)
