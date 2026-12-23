"""Additional test-only control. Preserve warm-up and every minibatch histogram."""
import argparse
import json
from pathlib import Path
from adaptive import (np,torch,features,OFFSETS,SHIFTS,measure,csv_write,fit,arm_info,
                      WARMUP,TEST_SEEDS,readrows,EPOCHS)


def run(root,data,device):
    test=root/'test'
    output=root/'batch'
    output.mkdir(exist_ok=True,parents=True)
    if (output/'scores.csv').exists():
        raise FileExistsError("Use a fresh output folder")
    active=json.loads((root/'selection.json').read_text())['primary']
    x,y=features(data,list(range(1,7)),device,False,True,bank_offsets=OFFSETS)
    z,t=features(data,list(range(7,11)),device,False,False)
    full=[]
    records=[]
    picks={}
    predictions={'truth':t.cpu().numpy().astype(np.uint8)}
    with np.load(test/'draws.npz') as source:
        for seed in TEST_SEEDS:
            replay=torch.tensor(source[f'0_{active}_{seed}'],dtype=torch.long,device=device)
            net,draws,hist,sec=fit(x,y,seed,active,replay,within_batch=True)
            assert torch.equal(draws[:WARMUP],replay[:WARMUP])
            scores,preds=measure(net,z,t,[7,8,9,10],'complex_aug',seed)
            full.extend(dict(r,arm='batch_replay') for r in scores)
            records.extend(dict(seed=seed,**r) for r in hist)
            picks[str(seed)]=draws.cpu().numpy().astype(np.int8)
            predictions[str(seed)]=preds
            print('Matched-batch control',seed,round(sec,2),flush=True)
    csv_write(output/'scores.csv',full)
    csv_write(output/'policy.csv',records)
    np.savez_compressed(output/'draws.npz',**picks)
    np.savez_compressed(output/'predictions.npz',**predictions)


def verify(root,device):
    test=root/'test'
    output=root/'batch'
    active=json.loads((root/'selection.json').read_text())['primary']
    cap=arm_info(active)[1]
    n=4320
    stages=readrows(test/'policy.csv')
    a={(int(r['seed']),int(r['epoch'])):float(r['train_nll']) for r in stages if r['arm']==active and int(r['epoch'])<=WARMUP}
    b={(int(r['seed']),int(r['epoch'])):float(r['train_nll']) for r in readrows(output/'policy.csv') if int(r['epoch'])<=WARMUP}
    assert len(a)==30 and a==b
    rows=readrows(output/'scores.csv')
    scores={(int(r['seed']),int(r['subject']),int(r['offset'])):int(r['correct']) for r in rows}
    assert len(scores)==len(rows)==360
    checks=0
    with np.load(test/'draws.npz') as src, np.load(output/'draws.npz') as dst, np.load(output/'predictions.npz') as pr:
        for seed in TEST_SEEDS:
            original=src[f'0_{active}_{seed}']
            shuffled=dst[str(seed)]
            assert np.array_equal(original[:WARMUP],shuffled[:WARMUP])
            assert np.any(original[WARMUP:]!=shuffled[WARMUP:])
            gen=torch.Generator(device=device).manual_seed(seed+505)
            for e in range(EPOCHS):
                batches=torch.randperm(n,device=device,generator=gen).split(128)
                for batch in batches:
                    torch.randint(2*cap+1,batch.shape,device=device,generator=gen)
                order=torch.cat(batches).cpu().numpy()
                for start in range(0,n,128):
                    ids=order[start:start+128]
                    assert np.array_equal(np.sort(original[e,ids]),np.sort(shuffled[e,ids]))
                    checks+=1
            np.testing.assert_array_equal(pr['truth'],np.tile(np.repeat(np.arange(12),60),4))
            hits=(pr[str(seed)]==pr['truth']).reshape(9,4,720).sum(-1)
            for j,d in enumerate(SHIFTS):
                for k in range(4):
                    assert scores[seed,k+7,d]==hits[j,k]
    print(checks,'matched batch histograms and 30 warmup losses verified.')
    controls=readrows(test/'scores.csv')
    for group,offsets in [('aligned',[0]),('shifted',SHIFTS[1:]),('extreme',[-16,16])]:
        def acc(source,arm):
            return np.array([np.mean([int(r['correct']) for r in source if r['arm']==arm and
               int(r['seed'])==s and int(r['offset']) in offsets]) for s in TEST_SEEDS])/7.2
        target=acc(controls,active)
        shuffled=acc(rows,'batch_replay')
        print(f"{group} {active} {target.mean():.5f} control {shuffled.mean():.5f} delta {(target-shuffled).mean():+.5f} pp, up {(target>shuffled).sum()}/10 seeds.")


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=Path('rerun'))
    p.add_argument('--data',type=Path,default=Path('data'))
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--verify-only',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    if not args.verify_only:
        run(args.results,args.data,args.device)
    verify(args.results,args.device)
