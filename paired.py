"""Count corrected and introduced mistakes on exactly matched test windows."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def compute(root):
    meta = json.loads((root/'metadata.json').read_text())
    people = meta["evaluation"]
    with np.load(root/'predictions.npz') as arc:
        truth = arc['truth'].reshape(1,1,len(people),12,15,4)
        def hits(arm):
            return np.stack([arc[f'{arm}_{s}'] for s in meta['seeds']]).reshape(
                len(meta['seeds']),len(meta['offsets']),len(people),12,15,4)==truth
        old,new = hits('complex'),hits('complex_aug')
    out=[]
    for name,mask in [('aligned',[0]),('shifted',list(range(1,9)))]:
        assert meta['offsets'][0]==0 and len(meta['offsets'])==9
        for p in [None]+people:
            i = slice(None) if p is None else people.index(p)
            a,b = old[:,mask][:,:,i],new[:,mask][:,:,i]
            rescued = int((~a & b).sum())
            broken = int((a & ~b).sum())
            out.append(dict(group=name,subject='all' if p is None else p,decisions=a.size,
                        both_right=int((a&b).sum()),both_wrong=int((~a&~b).sum()),
                        corrected=rescued,introduced=broken,delta_pp=(rescued-broken)*100/a.size))
    means = np.array([r['delta_pp'] for r in out if r['subject']!='all' and r['group']=='shifted'])
    omit = (means.sum()-means)/(len(means)-1)
    print(f"Shifted gain, sample SD {means.std(ddof=1):.3f} pp. Omit one test subject {omit.min():.3f} to {omit.max():.3f} pp.")
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=Path('results'))
    p.add_argument('--verify-only',action='store_true')
    args=p.parse_args()
    data=compute(args.results/'test')
    dest=args.results/'test'/'changes.csv'
    if args.verify_only:
        with dest.open(encoding='utf8',newline='') as f:
            assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in data]
    else:
        with dest.open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
