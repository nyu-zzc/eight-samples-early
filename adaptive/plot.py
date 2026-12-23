"""Plot paired changes from stored correct counts. See README for sampling units."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from audit import counts, OFFSETS, SEEDS, WINDOWS

width_mm = 183
TEAL='#007B72'
RUST='#B65324'
NAVY='#243D60'
GRAY='#687B85'
GRID='#E1E8EB'
INK='#172D40'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
    'font.size':8.5, 'xtick.labelsize':8,'ytick.labelsize':8,'axes.labelsize':9,
    'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#ABB8BC','axes.linewidth':.6,'legend.frameon':False,
    'xtick.major.size':2.5,'ytick.major.size':0,'legend.fontsize':8,
    'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'adaptive12'})


def save(fig,name):
    fig.canvas.draw()
    for t in fig.findobj(mpl.text.Text):
        if t.get_text() and t.get_visible():
            a,b,c,d=t.get_window_extent().extents
            if c>0 and d>0 and a<fig.bbox.width and b<fig.bbox.height:
                if min(a,b,fig.bbox.width-c,fig.bbox.height-d)<-1:
                    print("Check text",name,t.get_text())
    fig.savefig(out/(name+'.pdf'),metadata={'CreationDate':None})
    fig.savefig(out/(name+'.svg'),metadata={'Date':None})
    fig.savefig(out/(name+'.png'),dpi=300)
    if opts.tiff:
        fig.savefig(opts.tiff/(name+'.tiff'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)


def panel(fig,bounds,left,letter,title,axis):
    ax=fig.add_axes(bounds)
    ax.set_axisbelow(True)
    ax.grid(axis=axis,lw=.55,color=GRID,ls=(0,(2,2)))
    ax.tick_params(pad=4)
    fig.text(left,.945,letter,color=TEAL,weight='bold',size=11,va='center')
    fig.text(left+.031,.945,title,weight='bold',size=9.6,va='center')
    if axis=='x':
        ax.axvline(0,color=GRAY,lw=.8)
    else:
        ax.axhline(0,color=GRAY,lw=.8)
    return ax


def make():
    fig=plt.figure(figsize=(width_mm/25.4,3.05))
    a=panel(fig,[.084,.188,.434,.601],.005,'a','Gain over uniform ±8 by test offset','y')
    b=panel(fig,[.653,.188,.314,.601],.570,'b','Matched training ranges','x')
    order=np.argsort(OFFSETS)
    x=np.arange(len(order))
    a.set(xticks=x,xticklabels=[f'{OFFSETS[i]:+d}'.replace('-','−') if OFFSETS[i] else '0' for i in order],
          xlim=(-.55,8.55),xlabel='Test offset (samples)',ylabel='Accuracy change (pp)')
    for v in (0,8):
        a.axvspan(v-.5,v+.5,facecolor='#E5F3EF',ec='none',zorder=-2)
    upper,lower=.83,-.68
    for tag,key,mk,color,dx in [('Uniform ±16','fixed16','s',NAVY,-.145),
                               (label,primary,'o',TEAL,.145)]:
        delta=100*(test[key]-test['fixed8']).mean((0,1))[order]/WINDOWS
        a.vlines(x+dx,0,delta,lw=1.55,color=color,zorder=2)
        a.scatter(x+dx,delta,s=26 if mk=='o' else 18,marker=mk,edgecolors=color,
                  facecolors='white' if mk=='s' else color,lw=1.05,label=tag,zorder=3)
        lower,upper=min(lower,min(delta)-.1),max(upper,max(delta)+.1)
    a.set_ylim(lower,upper)
    a.yaxis.set_major_locator(MaxNLocator(8))
    a.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2,borderaxespad=0,
             columnspacing=1.05,handlelength=1,handletextpad=.45)
    rows=np.arange(10)[::-1]
    net=(loso[primary]-loso[matched])[:,:,1:].sum((0,2))
    shift=100*net/(WINDOWS*len(SEEDS['loso'])*(len(OFFSETS)-1))
    span=max(.4,abs(shift).max()*1.12)
    for row,d in zip(rows,shift):
        co=TEAL if d>0 else RUST if d<0 else GRAY
        b.hlines(row,0,d,color=co,lw=1.55)
        b.scatter(d,row,marker='o' if d>0 else 's' if d<0 else 'D',facecolor=co if d>=0 else 'white',
                  s=19,linewidth=1,edgecolor=co,zorder=3)
    b.set(yticks=rows,yticklabels=[f'S{i:02}' for i in range(1,11)],ylim=(-.68,9.68),
          xlim=(-span,span),xlabel='Shifted accuracy change (pp)')
    b.xaxis.set_major_locator(MaxNLocator(5,symmetric=True,steps=[1,2,2.5,5,10]))
    b.text(.5,1.1,label+' minus uniform ±'+cap,color=GRAY,
           transform=b.transAxes,ha='center',va='center',size=8.3)
    save(fig,'adaptive')


def matching_figure():
    from matching import load, group
    held, folds, replays = load(src)
    fig = plt.figure(figsize=(width_mm/25.4, 2.84))
    a = panel(fig, [.079, .202, .399, .599], .005, 'a', 'What changes with each control?', 'y')
    b = panel(fig, [.604, .202, .361, .599], .526, 'b', 'Same shifts, different windows', 'x')
    pairs = [('fixed16', 'fixed8'), ('radius16', 'fixed16'), ('radius16', 'batch_replay')]
    for d, band, color, label0 in [(-.18, 'near', NAVY, 'Test ±2, ±4, ±8'),
                                    (.18, 'far', TEAL, 'Test ±16')]:
        y = np.array([100*group(held[l]-held[r],band).mean()/WINDOWS for l,r in pairs])
        x = np.arange(3) + d
        a.bar(x, y, width=.305, color=color, label=label0, zorder=3)
        for xi, yi in zip(x,y):
            a.text(xi, yi+(.025 if yi>=0 else -.026), f'{yi:+.2f}'.replace('-', '−'),
                   color=color, ha='center', va='bottom' if yi>=0 else 'top', size=8.25, weight='bold')
    a.set(xticks=range(3), xticklabels=['Wider\nrange', 'Same\nlimit', 'Same\nshifts'],
          xlim=(-.55,2.55), ylabel='Accuracy change (pp)')
    a.set_ylim(min(-.27,a.get_ylim()[0]-.10), max(.76,a.get_ylim()[1]+.10))
    a.yaxis.set_major_locator(MaxNLocator(6))
    a.tick_params(axis='x', length=0, pad=6)
    a.spines['bottom'].set_visible(False)
    # Average the three training seeds before comparing five replay schedules per fold.
    delta = group(folds['radius16'] - replays, 'shifted').mean(axis=(1,3))*100/WINDOWS
    r = np.arange(10)[::-1]
    for j in range(10):
        v = delta[:,j]
        b.hlines(r[j],v.min(),v.max(),color='#AEC0C7',lw=1.05,zorder=2)
    b.scatter(delta, np.tile(r, (len(delta),1)), s=12, color='#8CA6B4',
              edgecolors='white', lw=.35, zorder=3, label='Shuffle')
    b.scatter(delta.mean(axis=0), r, s=27, marker='D', color=TEAL, edgecolors='white',
              lw=.65, zorder=4, label='Mean of five')
    lim=max(.25,abs(delta).max()*1.09)
    b.set(yticks=r,yticklabels=[f'S{i:02}' for i in range(1,11)], ylim=(-.72,9.72),
          xlim=(-lim,lim), xlabel='Adaptive minus shuffled (pp)')
    b.xaxis.set_major_locator(MaxNLocator(6,symmetric=True,steps=[1,2,2.5,5,10]))
    b.xaxis.labelpad=2.1
    for ax in (a,b):
        ax.legend(loc='lower center',bbox_to_anchor=(.5,1.034),ncol=2,borderaxespad=0,
                  columnspacing=1.3,handlelength=1,handletextpad=.47)
    save(fig,'matching')


def diagnostics():
    fig=plt.figure(figsize=(width_mm/25.4,2.86))
    a=panel(fig,[.161,.202,.356,.585],.006,'a','Gain over each training rule','x')
    b=panel(fig,[.669,.202,.307,.585],.562,'b','Changes by participant','x')
    batch=counts(src/"batch"/"scores.csv","test",batch=True)["batch_replay"]
    models=dict(test,batch=batch)
    categories=[('fixed8','Uniform ±8'),('fixed16','Uniform ±16'),('shuffled','Epoch shuffle'),('batch','Batch shuffle')]
    for j,(k,lab) in enumerate(categories):
        v=(test[primary]-models[k])[:,:,1:].mean((1,2))/7.2
        yy=3-j
        a.scatter(v,yy+np.linspace(-.25,.25,len(v)),s=12,color='#91AAB9',edgecolors='none',label='Seed' if j==0 else None,zorder=2)
        a.scatter(v.mean(),yy,marker='D',s=34,color=TEAL,lw=.65,edgecolors='white',zorder=3,label='Mean' if j==0 else None)
    a.set(yticks=range(4),yticklabels=[e[1] for e in categories][::-1],ylim=(-.55,3.55),
          xlabel=label+' minus comparator (pp)')
    a.margins(x=.10)
    a.xaxis.set_major_locator(MaxNLocator(5))
    people=np.arange(4)[::-1]
    z=(test[primary]-test['fixed8']).mean(0)/7.2
    dt=z[:,0]
    sh=z[:,1:].mean(1)
    for row,p,q in zip(people,dt,sh):
        b.plot([p,q],[row-.115,row+.115],color='#AFBFC8',lw=1.2)
    b.scatter(dt,people-.115,s=21,facecolor='white',edgecolor=RUST,lw=1.15,marker='s',label='On time',zorder=4)
    b.scatter(sh,people+.115,s=32,color=TEAL,edgecolor='white',lw=.7,label='Shifted',zorder=3)
    b.set(yticks=people,yticklabels=['S07','S08','S09','S10'],xlabel='Change from uniform ±8 (pp)',
          ylim=(-.56,3.56),xlim=(min(-.43,dt.min()-.06,sh.min()-.06),max(.45,dt.max()+.06,sh.max()+.06)))
    for ax in (a,b):
        ax.legend(loc='lower center',bbox_to_anchor=(.5,1.025),ncol=2,borderaxespad=0,columnspacing=1.3,handlelength=1)
    save(fig,'controls')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=Path(__file__).resolve().parent/Path('results'))
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/Path('figures'))
    p.add_argument('--tiff',type=Path)
    opts=p.parse_args()
    src,out=opts.results,opts.out
    out.mkdir(exist_ok=True,parents=True)
    if opts.tiff:
        opts.tiff.mkdir(exist_ok=True,parents=True)
    test=counts(src/'test'/'scores.csv','test')
    loso=counts(src/'loso'/'scores.csv','loso')
    primary=json.loads((src/'selection.json').read_text(encoding='utf-8-sig'))['primary']
    cap='16' if primary.endswith('16') else '8'
    label=('Adaptive ±' if primary.startswith('radius') else 'Hardest ±')+cap
    matched='fixed'+cap
    make()
    if (src/'batch'/'scores.csv').exists():
        diagnostics()
    if primary == 'radius16' and (src/'loso_replay'/'scores.csv').exists():
        matching_figure()
