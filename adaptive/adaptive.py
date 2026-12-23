"""Training-only temporal jitter adaptation on 12JFPM. See protocol.md."""
import argparse
import csv
import json
import time
from pathlib import Path

from run import (np, torch, nn, features, channels, network, measure, csv_write,
                 SEEDS, SHIFTS, EPOCHS, FS)
OFFSETS = tuple(dict.fromkeys(SHIFTS + tuple(range(-16,17))))
FIXED = ('fixed4','fixed8','fixed16')
CANDIDATES = ('radius8','target8','radius16','target16')
TEST_SEEDS = tuple(range(11,111,11))
WARMUP = 3


def arm_info(name):
    for prefix in ('fixed','radius','target'):
        if name.startswith(prefix):
            cap=int(name[len(prefix):])
            if cap in (4,8,16):
                return prefix,cap
    raise ValueError(name)


@torch.inference_mode()
def adapt(model,bank,y,lookup,cap,mode,rng,uniform,example_log=None):
    """Select offsets using the previous epoch's model on training data only."""
    if model.training:
        raise RuntimeError("Probing must leave dropout and batch normalization off")
    n=len(y)
    device=y.device
    inner=torch.randint(1,cap//2+1,(n,),device=device,generator=rng)
    outer=torch.randint(cap//2+1,cap+1,(n,),device=device,generator=rng)
    candidates=torch.stack((torch.zeros_like(inner),-inner,inner,-outer,outer),0)
    probes=lookup[16+candidates].reshape(-1)
    ii=torch.arange(n,device=device).repeat(5)
    losses=[]
    for s,i in zip(probes.split(1024),ii.split(1024)):
        out=model(channels(bank[s,i],'complex'))
        losses.append(nn.functional.cross_entropy(out,y[i],reduction="none"))
    loss=torch.cat(losses).reshape(5,n)
    worst=loss.argmax(0)
    hardest=candidates.gather(0,worst[None])[0]
    if mode=='target':
        chosen=hardest
    elif mode=='radius':
        small=torch.randint(-cap//2,cap//2+1,(n,),generator=rng,device=device)
        chosen=torch.where(worst==0,0,torch.where(worst<=2,small,uniform))
    else:
        raise ValueError(mode)
    explore=torch.rand(n,generator=rng,device=device)<0.25
    actual=torch.where(explore,uniform,chosen)
    if example_log is not None and mode == 'radius' and not example_log:
        # Record the first adaptive epoch without consuming any extra random draws.
        example_log.update(probes=candidates.T.cpu().numpy(), hardest=hardest.cpu().numpy(),
                           explore=explore.cpu().numpy(), chosen=actual.cpu().numpy())
    stat=torch.stack([(worst==0).float().mean(),((worst>0)&(worst<=2)).float().mean(),
                      (worst>2).float().mean(),explore.float().mean(),
                      (loss.max(dim=0).values-loss[0]).mean()])
    return actual,stat


def fit(bank,y,seed,arm,replay=None,*,within_batch=False,perm_seed=None,example_log=None):
    device=y.device
    if device.type=='cuda':
        torch.cuda.synchronize(device)
    start=time.perf_counter()
    mode,cap=arm_info(arm)
    torch.manual_seed(seed)
    # Same random streams as run.train for batch order, initialization and dropout.
    order=torch.Generator(device=device).manual_seed(seed+505)
    probe=torch.Generator(device=device).manual_seed(seed+1505)
    permute=torch.Generator(device=device).manual_seed(seed+2505 if perm_seed is None else perm_seed)
    lookup=torch.tensor([OFFSETS.index(d) for d in range(-16,17)],device=device)
    model=network().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS)
    traces=[]
    histories=[]
    n=len(y)
    for e in range(EPOCHS):
        batches=torch.randperm(n,device=device,generator=order).split(128)
        # Original implementation draws one integer per example, in batch order.
        draw=torch.cat([torch.randint(2*cap+1,i.shape,generator=order,device=device)-cap for i in batches])
        base=torch.empty_like(draw)
        base[torch.cat(batches)]=draw
        stats=None
        if replay is not None and within_batch:
            # Secondary control keeps warmup and the offset mix of every batch.
            actual=replay[e].clone()
            if e>=WARMUP:
                for i in batches:
                    actual[i]=replay[e,i[torch.randperm(len(i),generator=permute,device=device)]]
        elif replay is not None:
            actual=replay[e,torch.randperm(n,generator=permute,device=device)]
        elif mode!='fixed' and e>=WARMUP:
            actual,stats=adapt(model.eval(),bank,y,lookup,cap,mode,probe,base,example_log)
        else:
            actual=base
        model.train()
        traces.append(actual)
        slots=lookup[actual+16]
        total=torch.zeros((),device=device)
        for i in batches:
            opt.zero_grad(set_to_none=True)
            logits=model(channels(bank[slots[i],i],"complex"))
            loss=nn.functional.cross_entropy(logits,y[i])
            loss.backward()
            opt.step()
            total+=loss.detach()*len(i)
        schedule.step()
        histories.append((total/n,stats))
    offsets=torch.stack(traces)
    if device.type=='cuda':
        torch.cuda.synchronize(device)
    elapsed=time.perf_counter()-start
    history=[]
    for epoch,((loss,stats),d) in enumerate(zip(histories,offsets.cpu().numpy()),start=1):
        metrics=['hardest_zero','hardest_inner','hardest_outer','exploration','worst_minus_aligned_nll']
        history.append(dict(epoch=epoch,n_train=n,train_nll=loss.item(),mean_abs_samples=np.abs(d).mean(),
                   zero_fraction=(d==0).mean(),outer_fraction=(np.abs(d)>cap//2).mean(),
                   **dict(zip(metrics,stats.tolist() if stats is not None else ['']*5)),
                   **{f"d_{s}":int(k) for s,k in zip(range(-16,17),np.bincount(d+16,minlength=33))}))
    return model.eval(),offsets,history,elapsed


def readrows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def choose(rows):
    scores={a:float(np.mean([float(r["accuracy"]) for r in rows
                 if r["arm"]==a and int(r["offset"])!=0])) for a in CANDIDATES}
    if not all(np.isfinite(list(scores.values()))):
        raise ValueError("Missing development results")
    winners=[max((a for a in CANDIDATES if arm_info(a)[1]==c),key=scores.get) for c in (8,16)]
    return dict(development_shifted=scores,winners=winners,primary=max(winners,key=scores.get))


def partitions(stage):
    if stage=='dev':
        return [([1,2,3,4],[5,6])]
    if stage=='test':
        return [(list(range(1,7)),[7,8,9,10])]
    return [([i for i in range(1,11) if i!=s],[s]) for s in range(1,11)]


def run_stage(stage,bank,y,args):
    dest=args.out/stage
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"scores.csv").exists():
        raise FileExistsError(f"Use a fresh output directory. Found {dest/'scores.csv'}")
    if stage=='dev':
        arms=FIXED+CANDIDATES
        primary=None
    else:
        selection=json.loads((args.out/'selection.json').read_text())
        assert selection==choose(readrows(args.out/'dev'/'scores.csv'))
        primary=selection['primary']
        arms=FIXED+tuple(selection['winners'])+('shuffled',)
    seeds=TEST_SEEDS if stage=='test' else SEEDS
    rows,logs,times,preds,draws=[],[],[],{},{}
    start=time.perf_counter()
    reused=stage=='loso' and args.sweep
    if reused:
        prior=readrows(args.sweep)
        for r in prior:
            if int(r['radius']) in (4,8,16):
                rows.append(dict(seed=int(r['seed']),subject=int(r['subject']),arm='fixed'+r['radius'],
                                 offset=int(r['offset']),ms=float(r['ms']),n=int(r['n']),
                                 correct=int(r['correct']),accuracy=float(r['accuracy'])))
        assert len(rows)==810
    for train,test in partitions(stage):
        assert not set(train)&set(test)
        ix=lambda ids: torch.cat([torch.arange((i-1)*720,i*720,device=y.device) for i in ids])
        ti,vi=ix(train),ix(test)
        xb=bank.index_select(1,ti)
        yb=y[ti]
        xt=bank[:len(SHIFTS)].index_select(1,vi)
        yt=y[vi]
        if stage!='loso':
            preds['truth']=yt.cpu().numpy().astype(np.uint8)
        for seed in seeds:
            plan=None
            for a in arms:
                if reused and a in FIXED:
                    continue
                if a=='shuffled':
                    assert plan is not None
                name=primary if a=='shuffled' else a
                model,offsets,history,secs=fit(xb,yb,seed,name,plan if a=='shuffled' else None)
                if a==primary:
                    plan=offsets
                if a=='shuffled':
                    assert torch.equal(offsets.sort(dim=1).values,plan.sort(dim=1).values)
                batch,pred=measure(model,xt,yt,test,'complex_aug',seed)
                rows.extend(dict(r,arm=a) for r in batch)
                key=f'{a}_{seed}'
                fold=test[0] if stage=='loso' else 0
                if stage!='loso':
                    preds[key]=pred
                if a==primary or a=='shuffled':
                    draws[f'{fold}_{key}']=offsets.cpu().numpy().astype(np.int8)
                details=dict(fold=fold,seed=seed,arm=a)
                logs.extend(dict(**details,**h) for h in history)
                times.append(dict(**details,fit_seconds=secs))
                scores=[100*np.mean([r['accuracy'] for r in batch if (r['offset']==0)==zero]) for zero in [True,False]]
                print(f"{stage} {fold:02} {seed:3} {a:10} aligned {scores[0]:6.2f} shifted {scores[1]:6.2f}   fit {secs:.2f}s",flush=True)
                del model,offsets
        del xb,xt
        csv_write(dest/'scores.csv',rows)
    csv_write(dest/'policy.csv',logs)
    csv_write(dest/'time.csv',times)
    if preds:
        np.savez_compressed(dest/'predictions.npz',**preds)
    if draws:
        np.savez_compressed(dest/'draws.npz',**draws)
    if stage=='dev':
        selected=choose(rows)
        (args.out/'selection.json').write_text(json.dumps(selected,indent=2))
        print(selected,flush=True)
    meta=dict(stage=stage,seeds=seeds,arms=arms,splits=partitions(stage),offsets=SHIFTS,
              fixed_loso_source="prior sweep" if reused else "refit",epochs=EPOCHS,
              warmup=WARMUP,primary=primary,elapsed_s=round(time.perf_counter()-start,2),
              torch=torch.__version__,device=torch.cuda.get_device_name() if args.device=='cuda' else "CPU")
    (dest/'metadata.json').write_text(json.dumps(meta,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data'))
    p.add_argument('--download',action='store_true')
    p.add_argument('--out',type=Path,default=Path('rerun'))
    p.add_argument('--stages',nargs='+',choices=('dev','test','loso'),default=['dev','test','loso'])
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--sweep',type=Path,help="Reuse original fixed-width LOSO counts from sweep/scores.csv")
    args=p.parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    ids=range(1,7) if args.stages==['dev'] else range(1,11)
    bank,y=features(args.data,ids,args.device,args.download,True,bank_offsets=OFFSETS)
    for stage in args.stages:
        run_stage(stage,bank,y,args)


if __name__=='__main__':
    main()
