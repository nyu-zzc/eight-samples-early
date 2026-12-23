"""Generate machine-readable comparisons from the correct counts and epoch logs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from audit import counts, IDS, SEEDS, OFFSETS, WINDOWS

GROUPS={'aligned':[0],'shifted':list(range(1,9)),'extreme':[7,8],'inner':[1,2,3,4,5,6]}


def write(path, rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load(path):
    with path.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def analysis(base):
    choice=json.loads((base/'selection.json').read_text())['primary']
    means,contrasts,individuals,offsets,exposures=[],[],[],[],[]
    for stage in ('dev','test','loso'):
        folder=base/stage
        data=counts(folder/'scores.csv',stage)
        if stage=='test' and (base/'batch'/'scores.csv').exists():
            cell=np.full_like(data['fixed8'],-1)
            for row in load(base/'batch'/'scores.csv'):
                i=SEEDS[stage].index(int(row['seed']))
                j=IDS[stage].index(int(row['subject']))
                k=OFFSETS.index(int(row['offset']))
                assert cell[i,j,k]==-1
                cell[i,j,k]=int(row['correct'])
            assert (cell>=0).all()
            data['batch_replay']=cell
        labs=load(folder/'policy.csv')
        runtime=load(folder/'time.csv')
        for arm in data:
            train=[r for r in labs if r['arm']==arm and int(r['epoch'])>3]
            secs=[float(r['fit_seconds']) for r in runtime if r['arm']==arm]
            if train:
                rec=dict(stage=stage,arm=arm,runs=len(secs),median_fit_s=np.median(secs))
                def avg(key):
                    values=[float(r[key]) for r in train if r[key]!='']
                    return np.mean(values) if values else ''
                for k in ['mean_abs_samples','zero_fraction','outer_fraction','hardest_zero','hardest_inner','hardest_outer','exploration','worst_minus_aligned_nll']:
                    rec[k]=avg(k)
                exposures.append(rec)
        for group,nseeds in ([(stage, len(SEEDS[stage])), ('test_original3',3)] if stage=='test' else [(stage,len(SEEDS[stage]))]):
            for arm,cube in data.items():
                for j,d in enumerate(OFFSETS):
                    offsets.append(dict(group=group,arm=arm,offset=d,ms=d*1000/256,
                                        accuracy_pct=cube[:nseeds,:,j].mean()*100/WINDOWS))
                for endpoint,indices in GROUPS.items():
                    x=cube[:nseeds,:,indices]
                    assert x.shape==(nseeds,len(IDS[stage]),len(indices))
                    means.append(dict(group=group,arm=arm,endpoint=endpoint,accuracy_pct=x.mean()*100/WINDOWS,
                                      n_people=len(IDS[stage]),n_seeds=nseeds))
                    for kind,ids,vec in [('person',IDS[stage],x.mean((0,2))),('seed',SEEDS[stage][:nseeds],x.mean((1,2)))]:
                        for i,v in zip(ids,vec):
                            individuals.append(dict(group=group,arm=arm,endpoint=endpoint,unit=kind,id=i,accuracy_pct=v*100/WINDOWS))
                    for ref in ['fixed8','fixed16','shuffled','batch_replay','fixed4']:
                        if ref not in data or ref==arm:
                            continue
                        dif=x-data[ref][:nseeds,:,indices]
                        people=dif.mean((0,2))*100/WINDOWS
                        seeds=dif.mean((1,2))*100/WINDOWS
                        omit=(people.sum()-people)/(len(people)-1)
                        contrasts.append(dict(group=group,arm=arm,reference=ref,endpoint=endpoint,
                              delta_pp=dif.mean()*100/WINDOWS,person_sd_pp=people.std(ddof=1),seed_sd_pp=seeds.std(ddof=1),
                              people_up=(people>0).sum(),people_down=(people<0).sum(),seeds_up=(seeds>0).sum(),seeds_down=(seeds<0).sum(),
                              omit_min_pp=omit.min(),omit_max_pp=omit.max(),net_correct=int(dif.sum()),decisions=dif.size*WINDOWS))
    for name,rows in [('means',means),('contrasts',contrasts),('by_unit',individuals),
                      ('by_offset',offsets),('training',exposures)]:
        write(base/(name+'.csv'),rows)
    for r in contrasts:
        if r['arm']==choice and r['reference']!='fixed4' and r['endpoint']=='shifted':
            print(f"{r['group']} {choice} vs {r['reference']}: {r['delta_pp']:+.4f} pp, {r['people_up']} people up, {r['seeds_up']} seeds up")


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=Path('results'))
    analysis(p.parse_args().results)
