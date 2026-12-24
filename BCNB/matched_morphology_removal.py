#!/usr/bin/env python3
"""One frozen-model matched patch-removal study; not a causal morphology intervention.
Run in the existing nnMIL environment. No source data or checkpoints modified.

Repository use: set BEYOND_PREDICTION_DATA_ROOT to the directory containing
the original input/output structure (see root README). Computational
procedures are retained from the supplied research script. This portable
copy has not been rerun on the historical clinical datasets.
"""
from pathlib import Path
import os
import sys, json, gc
import numpy as np
import pandas as pd
import h5py
import torch
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

HOME = Path(os.environ.get("BEYOND_PREDICTION_DATA_ROOT", ".")).expanduser().resolve()
BASE = HOME / 'RGB_UNI' / 'BCNB_nnMIL_UNI_373D'
OUT = BASE / 'Matched_Morphology_Removal'
MODELS = [('UNI2-h','UNI2_1536',1536), ('Virchow','Virchow2560',2560)]
FEATURES = ['neoplastic_circularity_mean','neoplastic_extent_mean']
COUNT_CALIPER = 5
FRACTION_CALIPER = .05
MIN_NEO = 5
MIN_PAIRS = 2
RANDOM_REPS = 10
SEED = 20261127
TOL = 2e-4


def require(ok, msg):
    if not ok: raise ValueError(msg)


def checkpoint(path, device):
    try: obj = torch.load(path, map_location=device, weights_only=True)
    except TypeError: obj = torch.load(path, map_location=device)
    return obj.get('state_dict',obj)


def predict(trainer, x):
    t = torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0).to(trainer.device)
    lengths = torch.tensor([len(x)],dtype=torch.long,device=trainer.device)
    with torch.inference_mode():
        out = trainer.forward_model(t,lengths)
        logits = out['logits'] if isinstance(out,dict) else out
        return float(torch.softmax(logits.float(),dim=-1)[0,1].item())


def match(count, frac, shape):
    # Exclude absent/very sparse neoplastic populations and zero-filled shape values.
    eligible = np.flatnonzero((count>=MIN_NEO)&(shape>0)&(shape<=1)&(frac>0)&(frac<=1))
    k = int(np.floor(.1*len(eligible)))
    if k<MIN_PAIRS: return None,'too_few_eligible_patches',len(eligible)
    order = eligible[np.argsort(shape[eligible],kind='stable')]
    low, high = order[:k],order[-k:]
    dc = np.abs(count[high,None]-count[low][None,:])
    df = np.abs(frac[high,None]-frac[low][None,:])
    gap = shape[high,None]-shape[low][None,:]
    valid = (dc<=COUNT_CALIPER)&(df<=FRACTION_CALIPER)&(gap>1e-6)
    # Large penalty maximizes number of valid one-to-one pairs before minimizing imbalance.
    cost = np.where(valid,dc/COUNT_CALIPER+df/FRACTION_CALIPER, 10*(k+1))
    i,j = linear_sum_assignment(cost)
    ok = valid[i,j]
    h,l = high[i[ok]],low[j[ok]]
    if len(h)<MIN_PAIRS: return None,'too_few_matched_pairs',len(eligible)
    return (h,l), 'OK',len(eligible)


def removal(trainer,x,idx):
    keep = np.ones(len(x),dtype=bool); keep[idx]=False
    return predict(trainer,x[keep])


def summarize(data):
    rng=np.random.default_rng(SEED+1); rows=[]
    for (model,feature),d in data.groupby(['model','feature'],sort=False):
        d=d[d.status=='OK']
        for metric in ['abs_high','abs_low','abs_random','high_minus_low','high_minus_random','signed_high','signed_low','signed_random','signed_high_minus_low']:
            v=d[metric].to_numpy(float); n=len(v)
            if not n: continue
            boot=v[rng.integers(0,n,(2000,n))].mean(1)
            p=np.nan
            if metric=='high_minus_low' and n>=10:
                null=(v*rng.choice([-1.,1.],size=(10000,n))).mean(1)
                p=(1+np.sum(np.abs(null)>=abs(v.mean())))/10001
            rows.append(dict(model=model,feature=feature,metric=metric,n=n,mean=v.mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),p=p))
    s=pd.DataFrame(rows)
    if s.empty: return s
    # Holm correction over all four prespecified model-feature comparisons (including unavailable tests).
    s['p_holm']=np.nan
    ix=s.index[s.p.notna()].to_numpy(); ix=ix[np.argsort(s.loc[ix,'p'].to_numpy())]
    if len(ix): s.loc[ix,'p_holm']=np.minimum(1,np.maximum.accumulate(s.loc[ix,'p'].to_numpy()*(4-np.arange(len(ix)))))
    return s


def main():
    sys.path.insert(0,str(HOME))
    from nnMIL.training.trainers.classification_trainer import ClassificationTrainer
    OUT.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(SEED); rows=[]; cohort_ref=None
    for name,arm,dim in MODELS:
        root=BASE/f'nnMIL_{arm}_Nuclear373_5fold'
        cols=json.loads((root/'alignment_audit.json').read_text(encoding='utf-8'))['nuclear_feature_columns']
        require(len(cols)==373 and len(set(cols))==373,'Invalid saved nuclear column order')
        ix={c:cols.index(c) for c in ['count_neoplastic','fraction_neoplastic']+FEATURES}
        cohort={}
        for fold in range(1,6):
            task=root/'tasks'/f'TaskBCNB_{arm}_OuterFold{fold}'
            result=HOME/'nnMIL_results'/task.name/'nnmil'/'official_split'
            split=pd.read_csv(task/'dataset.csv',dtype={'slide_id':str})
            test=split.loc[split.split=='test',['slide_id','label']]
            saved=pd.read_csv(result/'results_nnmil.csv',dtype={'slide_id':str})
            require(set(test.slide_id)==set(saved.slide_id),'Test IDs mismatch')
            test=test.merge(saved[['slide_id','label','probability_class_1']],on='slide_id',validate='one_to_one',suffixes=('','_saved'))
            require(np.array_equal(test.label.astype(int),test.label_saved.astype(int)),'Label mismatch')
            trainer=ClassificationTrainer(str(task/'dataset_plan.json'),'simple_mil',fold=None)
            trainer.create_model(); trainer.model.load_state_dict(checkpoint(result/'best_nnmil.pth',trainer.device),strict=True); trainer.model.eval()
            for j,r in enumerate(test.itertuples(index=False),1):
                sid=r.slide_id
                require(sid not in cohort,'Repeated held-out patient: '+sid)
                cohort[sid]=(fold,int(r.label))
                if cohort_ref is not None: require(cohort_ref.get(sid)==cohort[sid],'Cross-model fold/label mismatch: '+sid)
                with h5py.File(root/f'features_{arm}'/(sid+'.h5'),'r') as f: x=np.asarray(f['features'][:],dtype=np.float32)
                with h5py.File(root/f'features_{arm}_Nuclear373'/(sid+'.h5'),'r') as f: z=np.asarray(f['features'][:],dtype=np.float32)
                require(x.ndim==2 and x.shape[1]==dim and z.shape==(len(x),dim+373) and np.array_equal(x,z[:,:dim]) and np.isfinite(z).all(),'Invalid aligned bags: '+sid)
                full=predict(trainer,x)
                require(np.isfinite(full) and abs(full-r.probability_class_1)<=TOL,'Original prediction mismatch: '+sid)
                nuc=z[:,dim:]; count=nuc[:,ix['count_neoplastic']]; frac=nuc[:,ix['fraction_neoplastic']]
                for feature in FEATURES:
                    shape=nuc[:,ix[feature]]; pair,status,n_eligible=match(count,frac,shape)
                    row=dict(model=name,feature=feature,fold=fold,slide_id=sid,label=int(r.label),n_patches=len(x),n_eligible=n_eligible,p_full=full,status=status)
                    if pair is not None:
                        h,l=pair; k=len(h)
                        ph=removal(trainer,x,h); pl=removal(trainer,x,l)
                        # Random baseline: choose one member of each matched pair independently.
                        pr=np.array([removal(trainer,x,np.where(rng.integers(0,2,k),h,l)) for _ in range(RANDOM_REPS)])
                        ah,al=abs(ph-full),abs(pl-full); ar=np.abs(pr-full).mean()
                        row.update(n_pairs=k,p_high=ph,p_low=pl,abs_high=ah,abs_low=al,abs_random=ar,high_minus_low=ah-al,high_minus_random=ah-ar,signed_high=ph-full,signed_low=pl-full,signed_random=(pr-full).mean(),signed_high_minus_low=ph-pl,shape_gap=float(np.mean(shape[h]-shape[l])),count_gap=float(np.mean(count[h]-count[l])),fraction_gap=float(np.mean(frac[h]-frac[l])),mean_abs_count_gap=float(np.mean(np.abs(count[h]-count[l]))),mean_abs_fraction_gap=float(np.mean(np.abs(frac[h]-frac[l]))),high_rows=json.dumps(h.tolist()),low_rows=json.dumps(l.tolist()))
                    rows.append(row)
                if j%25==0 or j==len(test): print(name,'fold',fold,j,'/',len(test),flush=True)
            del trainer; gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            pd.DataFrame(rows).to_csv(OUT/'patient_results_partial.csv',index=False)
        require(len(cohort)==1058 and sum(v[1] for v in cohort.values())==277,'Unexpected cohort')
        if cohort_ref is None: cohort_ref=cohort
        else: require(cohort==cohort_ref,'Cohort mismatch')
    data=pd.DataFrame(rows); data.to_csv(OUT/'patient_results.csv',index=False)
    coverage=data.groupby(['model','feature','status']).size().rename('n').reset_index(); coverage.to_csv(OUT/'eligibility.csv',index=False)
    print(coverage.to_string(index=False))
    if not (data.status=='OK').any(): print('No eligible comparisons. Do not relax criteria after viewing results.'); return
    s=summarize(data); s.to_csv(OUT/'summary.csv',index=False)
    balance=data[data.status=='OK'].groupby(['model','feature'])[['n_pairs','shape_gap','count_gap','fraction_gap','mean_abs_count_gap','mean_abs_fraction_gap']].agg(['mean','median']); balance.to_csv(OUT/'matching_balance.csv')
    print(s[s.metric=='high_minus_low'].to_string(index=False))
    fig,ax=plt.subplots(figsize=(8,4.5)); q=s[s.metric=='high_minus_low'].reset_index(drop=True)
    for i,r in q.iterrows():
        ax.hlines(i,r.ci_low,r.ci_high,color='C0'); ax.plot(r['mean'],i,'o',color='C0')
    ax.set_yticks(range(len(q)),[f"{r.model} | {r.feature.replace('neoplastic_','').replace('_mean','')} (n={r.n})" for r in q.itertuples()]); ax.invert_yaxis(); ax.axvline(0,ls='--',color='gray'); ax.set_xlabel('High minus low absolute HER2 probability change'); fig.tight_layout()
    for ext in ['pdf','png']: fig.savefig(OUT/f'matched_morphology_removal.{ext}',dpi=400,bbox_inches='tight')
    (OUT/'protocol.json').write_text(json.dumps(dict(seed=SEED,min_neoplastic=MIN_NEO,count_caliper=COUNT_CALIPER,fraction_caliper=FRACTION_CALIPER,min_pairs=MIN_PAIRS,random_reps=RANDOM_REPS,primary='circularity high-minus-low absolute change',secondary='extent',interpretation='Matched patch-removal sensitivity; not isolated causal morphology effect. Sign-flip inference assumes symmetric patient contrasts. Bootstrap conditional on frozen models. Random baseline samples one member per matched pair.'),indent=2),encoding='utf-8')
    print('Completed:',OUT); plt.show()

if __name__=='__main__': main()
