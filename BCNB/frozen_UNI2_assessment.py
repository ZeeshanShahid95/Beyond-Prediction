#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BCNB UNI2-only: ONE complete frozen nnMIL biological validation (UNI2-h).

No model training, no encoder extraction, no feature-bag changes.
Uses 5 existing UNI2_1536 nnMIL checkpoints, official held-out patients,
exactly matched UNI2_1536_Nuclear373 bags as external nuclear measurements.
Reproduces original probabilities before analyzing attention.

Runs all in one invocation:
  * held-out attention extraction; high/low 10% patches
  * nuclear morphology contrasts (10), multiscale Randić (200)
  * frozen top/bottom patch-removal inference and uncertainty
  * sign-flip tests, bootstrap 95% CIs, BH-FDR
  * HER2 strata, five-fold consistency
  * cellularity covariate associations (HC3 OLS)
  * low-cellularity contrast sensitivity, figures and audit

The 373D descriptors are NOT supplied to the UNI2-only model.
Patient-level covariate analysis is not causal or exact patch-level matching.
Outputs are isolated; source checkpoints/bags are never modified.

Repository use: set BEYOND_PREDICTION_DATA_ROOT to the directory containing
the original input/output structure (see root README). Computational
procedures are retained from the supplied research script. This portable
copy has not been rerun on the historical clinical datasets.
"""
from pathlib import Path
import os
import sys, re, traceback, json
import numpy as np
import pandas as pd
import h5py
import torch
from scipy.stats import spearmanr, t as student_t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HOME = Path(os.environ.get("BEYOND_PREDICTION_DATA_ROOT", ".")).expanduser().resolve()
BASE = HOME / 'RGB_UNI' / 'BCNB_nnMIL_UNI_373D'
FUSION = BASE / 'nnMIL_UNI2_1536_Nuclear373_5fold'
TASKS = FUSION / 'tasks'
RESULTS = HOME / 'nnMIL_results'
SOURCE = HOME / 'seg_bcnb_paper_patches' / 'BCNB_373D_Features_Final' / 'patch_features_373d.csv'
ROOT = FUSION / 'UNI2_unified_frozen_attention_nuclear_validation'
INPUT = ROOT / 'patient_level_high_low_validation.csv'
OUT = ROOT
MODEL = 'UNI2_1536'
ARMS = {'UNI2_1536':1536}
SEED = 20261121
N_BOOT = 2000
N_SIGNFLIP = 10000
FRACTION = .10
EXPECTED_N = 1058
TOL = 2e-4
RADIUS_PRIMARY = 50.0
# Set True to reuse an existing, fully validated patient-level CSV; set False
# to always reproduce frozen nnMIL inference and attention.
REUSE_VALIDATED_PATIENT_RESULTS = False

MORPH = [
 'count_neoplastic','fraction_neoplastic','fraction_connective',
 'neoplastic_area_px2_mean','neoplastic_perimeter_px_mean',
 'neoplastic_circularity_mean','neoplastic_solidity_mean',
 'neoplastic_extent_mean','neoplastic_eccentricity_mean',
 'nearest_median_px_neoplastic__connective'
]
TYPES = ['neoplastic','inflammatory','connective','dead','non_neoplastic_epithelial']
CELL_TYPES = TYPES

def checkpoint(path, device):
    try: o = torch.load(path, map_location=device, weights_only=True)
    except TypeError: o = torch.load(path, map_location=device)
    if isinstance(o,dict) and 'state_dict' in o: o=o['state_dict']
    if not isinstance(o,dict): raise ValueError('Unexpected checkpoint structure: '+str(path))
    return o


def feature_names():
    # Match EXACT column order used in the original 1909D bag construction.
    header = pd.read_csv(SOURCE, nrows=0)
    cols = [c for c in header.columns if c not in
            {'patient_id','roi_name','relative_path','n_nuclei'}]
    if len(cols)!=373: raise ValueError('Expected 373 feature columns, found %d' % len(cols))
    return cols


def read_bags(sid):
    """The two models were trained on precisely aligned patch rows."""
    pa=FUSION/'features_UNI2_1536'/(sid+'.h5')
    pf=FUSION/'features_UNI2_1536_Nuclear373'/(sid+'.h5')
    with h5py.File(pa,'r') as f: a=np.asarray(f['features'][:],dtype=np.float32)
    with h5py.File(pf,'r') as f: z=np.asarray(f['features'][:],dtype=np.float32)
    if a.ndim!=2 or a.shape[1]!=1536 or z.shape!=(len(a),1909) or len(a)<3:
        raise ValueError('Invalid UNI2 bags: '+sid)
    if not np.isfinite(a).all() or not np.isfinite(z).all():
        raise ValueError('Nonfinite UNI2 bags: '+sid)
    if not np.array_equal(a,z[:,:1536]):
        raise ValueError('UNI2-only and fused rows differ: '+sid)
    return a,z

def predict(trainer, x, attention=False):
    """Unpadded single-bag inference; original model evaluation path."""
    t=torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0).to(trainer.device)
    with torch.inference_mode():
        if attention:
            # The supplied SimpleMIL.forward has return_WSI_attn=True.
            out=trainer.model(t, return_WSI_attn=True)
        else:
            lengths=torch.tensor([len(x)],dtype=torch.long,device=trainer.device)
            out=trainer.forward_model(t,lengths)
        logits=out['logits'] if isinstance(out,dict) else out
        p=float(torch.softmax(logits.float(),dim=-1)[0,1].item())
        if not attention: return p
        if not isinstance(out,dict) or 'WSI_attn' not in out:
            raise RuntimeError('Model did not expose evaluation attention')
        att=out['WSI_attn'].detach().cpu().numpy().reshape(-1)
        if len(att)!=len(x) or not np.isfinite(att).all():
            raise ValueError('Invalid attention weights')
        if not np.isclose(att.sum(),1,atol=2e-5):
            raise ValueError('Attention weights do not sum to one')
        return p,att


def bootstrap_mean(v, rng, n=N_BOOT):
    v=np.asarray(v,dtype=float); v=v[np.isfinite(v)]
    if not len(v): return (np.nan,np.nan,np.nan)
    idx=rng.integers(0,len(v),size=(n,len(v)))
    means=v[idx].mean(axis=1)
    return float(v.mean()),float(np.quantile(means,.025)),float(np.quantile(means,.975))


def bh_adjust(p):
    p=np.asarray(p,dtype=float); q=np.full(len(p),np.nan)
    ok=np.flatnonzero(np.isfinite(p))
    if not len(ok): return q
    order=ok[np.argsort(p[ok])]; m=len(order)
    ranked=p[order]*m/np.arange(1,m+1)
    q[order]=np.minimum(1,np.minimum.accumulate(ranked[::-1])[::-1])
    return q


def signflip_p(values, rng, reps=10000):
    """Patient-level two-sided Monte Carlo sign-flip p-value for mean difference."""
    a=np.asarray(values,dtype=float);a=a[np.isfinite(a)]
    if len(a)<10:return np.nan
    obs=abs(a.mean()); hit=0
    for _ in range(reps):
        hit += (abs((a*rng.choice([-1.,1.],size=len(a))).mean())>=obs)
    return (hit+1)/(reps+1)


def plot_morph(morph_summary):
    if morph_summary.empty:return
    d=morph_summary.sort_values('feature').copy()
    fig,ax=plt.subplots(figsize=(10,max(4,0.43*len(d)+1)))
    y=np.arange(len(d)); lo=d['mean'].to_numpy()-d['ci_low'].to_numpy();hi=d['ci_high'].to_numpy()-d['mean'].to_numpy()
    ax.errorbar(d['mean'],y,xerr=[lo,hi],fmt='o',capsize=3)
    ax.axvline(0,color='gray',ls='--');ax.set_yticks(y,d['feature'].str.replace('_',' ',regex=False));ax.invert_yaxis()
    ax.set_xlabel('Within-patient high minus low attention mean (raw descriptor units)')
    ax.set_title('nnMIL: nuclear morphology and held-out patch attention\n95% patient-bootstrap intervals; association, not causation')
    fig.tight_layout();fig.savefig(OUT/'figure_morphology_high_low.png',dpi=220,bbox_inches='tight');plt.close(fig)


def plot_randic(summary):
    if summary.empty:return
    fig,axes=plt.subplots(len(TYPES),1,figsize=(10,13),sharex=True,layout='constrained')
    for ax,t in zip(axes,TYPES):
        d=summary[summary.cell_type==t].sort_values('radius')
        if len(d):
            x=d.radius.to_numpy(dtype=float)
            ax.plot(x,d['mean'].to_numpy(),lw=1.6)
            ax.fill_between(x,d.ci_low.to_numpy(),d.ci_high.to_numpy(),alpha=.2)
        ax.axhline(0,color='gray',ls='--',lw=.8);ax.set_ylabel(t.replace('_',' '),fontsize=9)
    axes[-1].set_xlabel('Randić radius (pixels)')
    fig.suptitle('nnMIL: within-patient high minus low attention Randić profiles\n95% patient-bootstrap intervals; association, not causation')
    fig.savefig(OUT/'figure_randic_high_low.png',dpi=220,bbox_inches='tight');plt.close(fig)


def plot_removal(summary):
    d=summary.set_index('metric'); names=['abs_change_high','abs_change_low','high_minus_low']
    fig,ax=plt.subplots(figsize=(9,4))
    for i,k in enumerate(names):
        r=d.loc[k];ax.errorbar(r['mean'],i,xerr=[[r['mean']-r['ci_low']],[r['ci_high']-r['mean']]],fmt='o',capsize=4)
    ax.set_yticks(range(3),['Remove highest 10%','Remove lowest 10%','High minus low influence'])
    ax.invert_yaxis();ax.axvline(0,color='gray',ls='--');ax.set_xlabel('Absolute change in HER2 probability')
    ax.set_title('nnMIL: frozen-model held-out patch removal\n95% patient-bootstrap intervals')
    fig.tight_layout();fig.savefig(OUT/'figure_patch_removal.png',dpi=220,bbox_inches='tight');plt.close(fig)


def run_arm(arm, dimension, cols, name_to_idx, chosen, rcols):
    global OUT
    from nnMIL.training.trainers.classification_trainer import ClassificationTrainer
    root_out=FUSION/'UNI2_unified_frozen_attention_nuclear_validation'
    OUT=root_out
    OUT.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(SEED)
    patient_rows=[]
    for fold in range(1,6):
        print('\n'+'='*72+'\n'+arm+' | FOLD '+str(fold)+' / 5\n'+'='*72,flush=True)
        task=TASKS/('TaskBCNB_%s_OuterFold%d'%(arm,fold))
        result=RESULTS/task.name/'nnmil'/'official_split'
        plan=task/'dataset_plan.json'; ckpt=result/'best_nnmil.pth'; ref=result/'results_nnmil.csv'
        for p in (plan,ckpt,ref,task/'dataset.csv'):
            if not p.is_file():raise FileNotFoundError(str(p))
        split=pd.read_csv(task/'dataset.csv',dtype={'slide_id':str})
        test=split.loc[split.split=='test',['slide_id','label']].copy()
        saved=pd.read_csv(ref,dtype={'slide_id':str})
        if saved.slide_id.duplicated().any() or test.slide_id.duplicated().any():
            raise ValueError('Duplicate test patient IDs')
        if set(test.slide_id)!=set(saved.slide_id):
            raise ValueError('Saved predictions do not match test patient IDs')
        test=test.merge(saved[['slide_id','label','probability_class_1']],on='slide_id',
                        validate='one_to_one',suffixes=('','_saved'))
        if not np.array_equal(test.label.astype(int),test.label_saved.astype(int)):
            raise ValueError('Test labels disagree')
        trainer=ClassificationTrainer(str(plan),'simple_mil',fold=None)
        trainer.create_model()
        trainer.model.load_state_dict(checkpoint(ckpt,trainer.device),strict=True)
        trainer.model.eval()
        for j,r in enumerate(test.itertuples(index=False),1):
            a,z=read_bags(r.slide_id)
            x=a if arm=='UNI2_1536' else z
            n=len(x)
            full,att=predict(trainer,x,attention=True)
            if abs(full-float(r.probability_class_1))>TOL:
                raise RuntimeError('Frozen prediction mismatch: %s %s %.8f vs %.8f'%
                                   (arm,r.slide_id,full,r.probability_class_1))
            k=max(1,int(np.floor(FRACTION*n)))
            if 2*k>=n:raise ValueError('Too few patches: '+r.slide_id)
            order=np.argsort(att,kind='stable'); low=order[:k]; high=order[-k:]
            keep_high=np.ones(n,dtype=bool); keep_high[high]=False
            keep_low=np.ones(n,dtype=bool); keep_low[low]=False
            p_high=predict(trainer,x[keep_high]); p_low=predict(trainer,x[keep_low])
            change_high=abs(full-p_high); change_low=abs(full-p_low)
            row={'model':arm,'fold':fold,'slide_id':r.slide_id,'label':int(r.label),
                 'n_patches':n,'k_removed':k,'p_full':full,
                 'p_remove_high':p_high,'p_remove_low':p_low,
                 'abs_change_high':change_high,'abs_change_low':change_low,
                 'high_minus_low':change_high-change_low,
                 'mean_attention_high':float(att[high].mean()),
                 'mean_attention_low':float(att[low].mean()),
                 'n_nuclear_matched':n,'n_high_matched':len(high),'n_low_matched':len(low)}
            nuclear=z[:,1536:]
            for c in chosen:
                v=nuclear[:,name_to_idx[c]]
                row['morph__'+c]=float(v[high].mean()-v[low].mean())
            for c,t,rad in rcols:
                v=nuclear[:,name_to_idx[c]]
                row['randic__'+c]=float(v[high].mean()-v[low].mean())
            patient_rows.append(row)
            if j%75==0 or j==len(test):
                print('  %d/%d held-out patients'%(j,len(test)),flush=True)
        pd.DataFrame(patient_rows).to_csv(OUT/'patient_results_partial.csv',index=False)
        del trainer
        if torch.cuda.is_available():torch.cuda.empty_cache()
    df=pd.DataFrame(patient_rows)
    if len(df)!=EXPECTED_N or df.slide_id.duplicated().any():
        raise RuntimeError('Expected %d unique held-out patients, got %d'%
                           (EXPECTED_N,len(df)))
    df.to_csv(OUT/'patient_level_high_low_validation.csv',index=False)
    removal=[]
    for c in ['abs_change_high','abs_change_low','high_minus_low']:
        mean,lo,hi=bootstrap_mean(df[c],rng)
        removal.append({'model':arm,'metric':c,'mean':mean,'ci_low':lo,'ci_high':hi,'n':len(df)})
    removal=pd.DataFrame(removal)
    removal.to_csv(OUT/'removal_summary_bootstrap.csv',index=False)
    morph=[]
    for c in chosen:
        vals=df['morph__'+c]
        mean,lo,hi=bootstrap_mean(vals,rng)
        morph.append({'model':arm,'feature':c,'n':int(np.isfinite(vals).sum()),
                      'mean':mean,'ci_low':lo,'ci_high':hi,
                      'p_signflip':signflip_p(vals,rng)})
    morph=pd.DataFrame(morph)
    morph['q_bh']=bh_adjust(morph.p_signflip)
    morph.to_csv(OUT/'morphology_high_low_fdr.csv',index=False)
    randic=[]
    for c,t,rad in rcols:
        mean,lo,hi=bootstrap_mean(df['randic__'+c],rng)
        randic.append({'model':arm,'feature':c,'cell_type':t,'radius':rad,
                       'n':int(df['randic__'+c].notna().sum()),
                       'mean':mean,'ci_low':lo,'ci_high':hi})
    randic=pd.DataFrame(randic)
    randic.to_csv(OUT/'randic_profiles_bootstrap.csv',index=False)
    associations=[]
    for c in chosen:
        x=df['morph__'+c].to_numpy(); y=df.high_minus_low.to_numpy()
        valid=np.isfinite(x)&np.isfinite(y)
        if valid.sum()<10 or np.unique(x[valid]).size<3:continue
        rho,p=spearmanr(x[valid],y[valid])
        associations.append({'model':arm,'feature':c,'n':int(valid.sum()),
                             'spearman_rho':float(rho),'p_value':float(p)})
    assoc=pd.DataFrame(associations)
    if len(assoc):assoc['q_bh']=bh_adjust(assoc.p_value)
    assoc.to_csv(OUT/'exploratory_morphology_influence_correlations.csv',index=False)
    df[['slide_id','fold','n_patches','n_nuclear_matched','n_high_matched','n_low_matched']].to_csv(
        OUT/'patch_matching_audit.csv',index=False)
    plot_morph(morph);plot_randic(randic);plot_removal(removal)
    print('\n'+arm+' VALIDATION COMPLETE')
    print(removal.to_string(index=False))
    return df,removal,morph



def require(cond,msg):
    if not cond: raise RuntimeError(msg)

def bootstrap(v,seed):
    a=np.asarray(v,float);a=a[np.isfinite(a)]
    if not len(a):return {'n':0,'mean':np.nan,'ci_low':np.nan,'ci_high':np.nan}
    rng=np.random.default_rng(seed)
    vals=np.empty(N_BOOT)
    for i in range(N_BOOT):vals[i]=a[rng.integers(len(a),size=len(a))].mean()
    return {'n':len(a),'mean':float(a.mean()),'ci_low':float(np.quantile(vals,.025)),
            'ci_high':float(np.quantile(vals,.975))}

def signflip(v,seed):
    a=np.asarray(v,float);a=a[np.isfinite(a)]
    if len(a)<10:return np.nan
    if not np.any(a):return 1.
    rng=np.random.default_rng(seed);obs=abs(a.mean());hits=0
    for i in range(N_SIGNFLIP):
        hits += abs((a*rng.choice([-1.,1.],size=len(a))).mean()) >= obs
    return (hits+1)/(N_SIGNFLIP+1)

def bh(p):
    p=np.asarray(p,float);q=np.full(len(p),np.nan)
    ix=np.flatnonzero(np.isfinite(p));order=ix[np.argsort(p[ix])]
    if len(order):q[order]=np.minimum(1,np.minimum.accumulate((p[order]*len(order)/np.arange(1,len(order)+1))[::-1])[::-1])
    return q

def ols_hc3(y, X, names):
    """OLS with heteroskedasticity-robust HC3 SE; coefficient tests descriptive."""
    y=np.asarray(y,float);X=np.asarray(X,float)
    good=np.isfinite(y)&np.isfinite(X).all(axis=1);y=y[good];X=X[good]
    if len(y)<=X.shape[1]+5 or np.linalg.matrix_rank(X)<X.shape[1]:
        return {'n':len(y),'status':'insufficient_n_or_rank'}
    b=np.linalg.lstsq(X,y,rcond=None)[0];res=y-X@b
    inv=np.linalg.pinv(X.T@X)
    lev=np.einsum('ij,jk,ik->i',X,inv,X)
    u=res/np.maximum(1-lev,1e-8)
    cov=inv@((X*u[:,None]).T@(X*u[:,None]))@inv
    se=np.sqrt(np.maximum(0,np.diag(cov)))
    dof=len(y)-X.shape[1]
    p=2*student_t.sf(np.abs(np.divide(b,se,out=np.zeros_like(b),where=se>0)),dof)
    crit=student_t.ppf(.975,dof)
    return {'n':len(y),'status':'ok','coefficients':{k:{'beta':float(v),'se_hc3':float(s),
      'ci_low':float(v-crit*s),'ci_high':float(v+crit*s),'p_hc3':float(pp)}
      for k,v,s,pp in zip(names,b,se,p)}}

def final_analysis():
    require(INPUT.is_file(),f'Missing original patient contrasts: {INPUT}')
    OUT.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(INPUT,dtype={'slide_id':str},low_memory=False)
    require({'model','slide_id','fold','label','n_patches','abs_change_high','abs_change_low','high_minus_low'}.issubset(data),
            'Patient file lacks essential frozen-validation columns')
    d=data[data.model.eq(MODEL)].copy().sort_values('slide_id').reset_index(drop=True)
    require(len(d)==EXPECTED_N and d.slide_id.is_unique,'Expected 1,058 unique UNI2-only held-out patients')
    require(set(d.fold.astype(int))=={1,2,3,4,5},'Expected exactly folds 1–5')
    require(set(d.label.astype(int)).issubset({0,1}) and d.label.nunique()==2,'Binary HER2 labels missing')
    require(np.isfinite(d[['n_patches','abs_change_high','abs_change_low','high_minus_low']].to_numpy(float)).all(),
            'Nonfinite core patient-level results')
    require(np.allclose(d.abs_change_high-d.abs_change_low,d.high_minus_low,atol=1e-6),
            'Saved high-minus-low removal differences inconsistent')
    for c in MORPH:require('morph__'+c in d,'Missing morphology contrast: '+c)
    randic=[]
    for col in d:
        if not col.startswith('randic__'):continue
        m=re.fullmatch(r'randic__randic_(.+?)_r([0-9]+(?:\.[0-9]+)?)',col,re.I)
        if m and m.group(1).lower() in CELL_TYPES:
            randic.append((col,m.group(1).lower(),float(m.group(2))))
    require(len(randic)==200,'Expected 200 Randić columns; found '+str(len(randic)))
    for ty in CELL_TYPES:
        rr=sorted(r for _,t,r in randic if t==ty)
        require(len(rr)==40 and len(set(rr))==40,'Expected 40 distinct radii for '+ty)
    require(np.isfinite(d[['morph__'+c for c in MORPH]+[c for c,_,_ in randic]].to_numpy(float)).all(),
            'Nonfinite nuclear contrast values')
    audit={'model':MODEL,'patients':len(d),'HER2_negative':int((d.label==0).sum()),
      'HER2_positive':int((d.label==1).sum()),'fold_counts':d.fold.value_counts().sort_index().to_dict(),
      'randic_features':len(randic),'morphology_features':len(MORPH),
      'source':str(INPUT),'note':'Frozen inference was performed or resumed before this analysis; no training'}
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2,default=int),encoding='utf-8')
    removal=[]
    for i,c in enumerate(['abs_change_high','abs_change_low','high_minus_low']):
        removal.append({'metric':c,**bootstrap(d[c],SEED+i),
                        'p_signflip':signflip(d[c],SEED+50+i)})
    pd.DataFrame(removal).to_csv(OUT/'patch_removal_summary.csv',index=False)
    morphology=[]
    for i,c in enumerate(MORPH):
        morphology.append({'feature':c,**bootstrap(d['morph__'+c],SEED+100+i),
                          'p_signflip':signflip(d['morph__'+c],SEED+200+i)})
    morph=pd.DataFrame(morphology);morph['q_bh']=bh(morph.p_signflip)
    morph.to_csv(OUT/'morphology_summary.csv',index=False)
    rr=[]
    for i,(c,ty,r) in enumerate(randic):
        rr.append({'feature':c,'cell_type':ty,'radius':r,
                   **bootstrap(d[c],SEED+300+i),'p_signflip':signflip(d[c],SEED+600+i)})
    rs=pd.DataFrame(rr).sort_values(['cell_type','radius']).reset_index(drop=True)
    rs['q_bh']=bh(rs.p_signflip) # one prespecified 200-feature FDR family
    rs.to_csv(OUT/'randic_200_fdr.csv',index=False)
    summary=[]
    for ty in CELL_TYPES:
        q=rs[rs.cell_type==ty]
        x=q.loc[np.isclose(q.radius,RADIUS_PRIMARY)]
        require(len(x)==1,'Missing primary radius 50px for '+ty)
        summary.append({'cell_type':ty,'n_significant_radii_q05':int((q.q_bh<.05).sum()),
                        'n_positive_radii':int((q['mean']>0).sum()),
                        'n_negative_radii':int((q['mean']<0).sum()),
                        'primary_radius_px':RADIUS_PRIMARY,'delta_at_50px':float(x['mean'].iloc[0]),
                        'q_at_50px':float(x.q_bh.iloc[0])})
    pd.DataFrame(summary).to_csv(OUT/'randic_cell_type_summary.csv',index=False)
    # HER2 strata: test each group, and directly test differences BETWEEN groups.
    strata=[]
    targets=[('morph__'+c,'morphology',c) for c in MORPH]
    targets += [(c,'randic_primary',ty) for c,ty,r in randic if np.isclose(r,RADIUS_PRIMARY)]
    for i,(c,kind,feat) in enumerate(targets):
        g0=d.loc[d.label.eq(0),c].to_numpy(float)
        g1=d.loc[d.label.eq(1),c].to_numpy(float)
        for lab,values in [(0,g0),(1,g1)]:
            strata.append({'family':kind,'feature':feat,'label':lab,
                           **bootstrap(values,SEED+1000+10*i+lab),
                           'p_within_group_signflip':signflip(values,SEED+2000+10*i+lab)})
        # Difference of subgroup means with stratified bootstrap, not a sign-flip test.
        a=bootstrap(g1,SEED+3000+i);b=bootstrap(g0,SEED+4000+i)
        rng=np.random.default_rng(SEED+5000+i)
        bs=np.array([g1[rng.integers(len(g1),size=len(g1))].mean()-
                     g0[rng.integers(len(g0),size=len(g0))].mean() for _ in range(N_BOOT)])
        strata.append({'family':kind,'feature':feat,'label':'HER2_positive_minus_negative',
                       'n':len(g0)+len(g1),'mean':float(g1.mean()-g0.mean()),
                       'ci_low':float(np.quantile(bs,.025)),'ci_high':float(np.quantile(bs,.975)),
                       'p_within_group_signflip':np.nan})
    strata=pd.DataFrame(strata)
    strata['q_bh_within_label']=np.nan
    for lab in (0,1):
        for fam in ('morphology','randic_primary'):
            ix=strata.index[(strata.label==lab)&(strata.family==fam)]
            strata.loc[ix,'q_bh_within_label']=bh(strata.loc[ix,'p_within_group_signflip'])
    strata.to_csv(OUT/'HER2_stratified_morphology_and_primary_randic.csv',index=False)
    fold=[]
    for c,kind,feat in targets:
        for f,group in d.groupby('fold'):
            fold.append({'family':kind,'feature':feat,'fold':int(f),
                         **bootstrap(group[c],SEED+6000+int(f))})
    folds=pd.DataFrame(fold);folds.to_csv(OUT/'fold_consistency.csv',index=False)
    # Sensitivity: restrict to patients where high and low patch groups have
    # comparable neoplastic-cell abundance; does NOT ensure patch-level matching.
    nc=d['morph__count_neoplastic'].to_numpy(float)
    nf=d['morph__fraction_neoplastic'].to_numpy(float)
    subsets={'all_patients':np.ones(len(d),dtype=bool),
       'abs_fraction_delta_le_0.05':np.abs(nf)<=.05,
       'abs_count_delta_le_5':np.abs(nc)<=5,
       'both_count_le_5_and_fraction_le_0.05':(np.abs(nc)<=5)&(np.abs(nf)<=.05)}
    sensitivity=[]
    for ty in CELL_TYPES:
        c=next(c for c,t,r in randic if t==ty and np.isclose(r,RADIUS_PRIMARY))
        for j,(key,mask) in enumerate(subsets.items()):
            s=bootstrap(d.loc[mask,c],SEED+7000+len(sensitivity))
            sensitivity.append({'cell_type':ty,'radius':RADIUS_PRIMARY,'subset':key,
                                'eligible_fraction':float(mask.mean()),**s,
                                'interpretation':'Descriptive; not exact patch-level matching'})
    pd.DataFrame(sensitivity).to_csv(OUT/'low_cellularity_contrast_sensitivity.csv',index=False)
    # Adjust patient-level ΔR for patient-level Δneoplastic count, fraction,
    # total bag size, HER2 label and fixed held-out fold. Report standardized
    # regression associations; never call adjusted intercept an independent effect.
    cov=pd.DataFrame({'delta_neoplastic_count':nc,'delta_neoplastic_fraction':nf,
        'log1p_n_patches':np.log1p(d.n_patches.to_numpy(float)),
        'HER2_positive':d.label.to_numpy(float)})
    for f in range(2,6):cov['fold_'+str(f)]=(d.fold.to_numpy(int)==f).astype(float)
    X=np.column_stack([np.ones(len(d)),cov.to_numpy(float)])
    names=['intercept']+list(cov.columns)
    adj=[]
    for c,ty,r in randic:
        fit=ols_hc3(d[c].to_numpy(float),X,names)
        row={'feature':c,'cell_type':ty,'radius':r,'n':fit['n'],'status':fit['status']}
        if fit['status']=='ok':
            for var in ['delta_neoplastic_count','delta_neoplastic_fraction']:
                v=fit['coefficients'][var]
                for stat,value in v.items():row[var+'_'+stat]=value
            row['R2']=float(1-np.sum((d[c].to_numpy(float)-X@np.linalg.lstsq(X,d[c].to_numpy(float),rcond=None)[0])**2)/
                                 max(np.sum((d[c].to_numpy(float)-d[c].mean())**2),1e-12))
        adj.append(row)
    pd.DataFrame(adj).to_csv(OUT/'randic_200_cellularity_covariate_associations.csv',index=False)
    # Plot ONLY primary model, no redundant fusion arm.
    fig,axes=plt.subplots(5,1,figsize=(10,12),sharex=True,layout='constrained')
    for ax,ty in zip(axes,CELL_TYPES):
        x=rs[rs.cell_type.eq(ty)].sort_values('radius')
        ax.plot(x.radius,x['mean'],lw=1.7)
        ax.fill_between(x.radius.to_numpy(float),x.ci_low.to_numpy(float),x.ci_high.to_numpy(float),alpha=.2)
        sig=x[x.q_bh<.05]
        ax.scatter(sig.radius,sig['mean'],s=10,label='FDR q<0.05')
        ax.axhline(0,color='gray',ls='--',lw=.8);ax.axvline(RADIUS_PRIMARY,color='gray',ls=':',lw=.7)
        ax.set_ylabel(ty.replace('_',' '));ax.legend(fontsize=7,loc='best')
    axes[-1].set_xlabel('Graph radius (pixels)')
    fig.suptitle('Frozen UNI2-only: high minus low attention Randić contrasts\nPatient-bootstrap 95% CIs; association only')
    fig.savefig(OUT/'figure_UNI2_only_randic_profiles.png',dpi=200,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,6))
    y=np.arange(len(morph)); ax.errorbar(morph['mean'],y,
        xerr=[morph['mean']-morph.ci_low,morph.ci_high-morph['mean']],fmt='o',capsize=3)
    ax.axvline(0,color='gray',ls='--');ax.set_yticks(y,morph.feature.str.replace('_',' ',regex=False));ax.invert_yaxis()
    ax.set_xlabel('High minus low attention (raw descriptor units)')
    ax.set_title('Frozen UNI2-only: nuclear morphology; 95% patient-bootstrap CI')
    fig.tight_layout();fig.savefig(OUT/'figure_UNI2_only_morphology.png',dpi=200);plt.close(fig)
    notes='''INTERPRETATION AND LIMITATIONS (READ BEFORE MANUSCRIPT CLAIMS)\n\n'''+\
'''1. All analyses are observational associations with frozen UNI2-only attention.\n'''+\
'''2. Patient-level high-minus-low Randić contrasts are strongly confounded by nuclear abundance and graph size.\n'''+\
'''3. OLS HC3 regressions test how patient-level graph contrasts co-vary with count/fraction contrasts, bag size, HER2 label, and fold. They DO NOT test a causal residual graph effect or prove that attention selects topology independent of cell count.\n'''+\
'''4. Restricting to patients with near-zero cell-count/fraction contrasts is a sensitivity analysis, NOT within-patient patch matching; inspect subset n and confidence intervals.\n'''+\
'''5. HER2-stratified within-group associations do not by themselves demonstrate HER2 specificity. Examine the between-label confidence intervals, and treat this as post-hoc exploratory.\n'''+\
'''6. Randić values depend on the precise graph construction and radius. Do not interpret larger values automatically as stronger biological connectivity.\n'''+\
'''7. All 200 Randić tests use a single within-model BH family. The 10 morphology tests use a separate prespecified BH family.\n'''+\
'''8. Patch-removal probabilities measure model sensitivity to attention-ranked patches, not biological causality.\n'''+\
'''9. Biological confirmation still requires blinded review of H&E patches by a pathologist, segmentation QC, and ideally true patch-level matching for neoplastic count/density before comparing Randić. Those cannot be completed using saved patient-level contrasts alone.\n'''+\
'''10. No model retraining, re-extraction or re-inference is performed. Original results are not modified.\n'''
    (OUT/'READ_ME_INTERPRETATION.txt').write_text(notes,encoding='utf-8')
    print('\nFINAL AUDIT',json.dumps(audit,indent=2,default=int))
    print('\nPATCH REMOVAL\n',pd.DataFrame(removal).to_string(index=False))
    print('\nMORPHOLOGY\n',morph[['feature','mean','ci_low','ci_high','q_bh']].to_string(index=False))
    print('\nRANDIC PRIMARY RADIUS / SIGNIFICANT RADII\n',pd.DataFrame(summary).to_string(index=False))
    print('\nCOMPLETED: all computable saved-data analyses; no retraining. Outputs:',OUT)
    print('CRITICAL: patch-level count matching and pathologist confirmation remain external validation, not computable from this input.')


def main():
    global OUT
    ROOT.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(HOME))
    for p in (SOURCE,TASKS,FUSION/'features_UNI2_1536',
              FUSION/'features_UNI2_1536_Nuclear373'):
        if not p.exists(): raise FileNotFoundError('Missing source: '+str(p))
    print('MODEL:', MODEL, '| FUSION:', FUSION, flush=True)
    print('CHECKPOINTS: ', RESULTS, flush=True)
    for fold in range(1, 6):
        task = TASKS / f'TaskBCNB_{MODEL}_OuterFold{fold}'
        res = RESULTS / task.name / 'nnmil' / 'official_split'
        for fp in [task / 'dataset_plan.json', task / 'dataset.csv',
                   res / 'best_nnmil.pth', res / 'results_nnmil.csv']:
            if not fp.is_file():
                raise FileNotFoundError('Frozen UNI2 source not found: ' + str(fp))
    cols=feature_names()
    name_to_idx={c:i for i,c in enumerate(cols)}
    chosen=[c for c in MORPH if c in name_to_idx]
    if len(chosen)!=len(MORPH):
        raise ValueError('Missing prespecified morphology columns: '+str(sorted(set(MORPH)-set(chosen))))
    rcols=[]
    for c in cols:
        m=re.fullmatch(r'randic_(.+?)_r([0-9]+(?:\.[0-9]+)?)',c,re.I)
        if m and m.group(1).lower() in TYPES:
            rcols.append((c,m.group(1).lower(),float(m.group(2))))
    if len(rcols)!=200 or any(sum(t==ty for _,t,_ in rcols)!=40 for ty in TYPES):
        raise ValueError('Expected 200 Randić features: five cell types x 40 radii; got '+str(len(rcols)))
    if REUSE_VALIDATED_PATIENT_RESULTS and INPUT.is_file():
        print('Reusing saved patient-level UNI2-only results:',INPUT)
        # Validate inventory, labels, columns and source model before reuse.
        prior=pd.read_csv(INPUT,dtype={'slide_id':str},low_memory=False)
        needed={'model','fold','slide_id','label','n_patches','p_full','p_remove_high','p_remove_low',
                'abs_change_high','abs_change_low','high_minus_low'}
        needed|={'morph__'+c for c in chosen}
        needed|={'randic__'+c for c,_,_ in rcols}
        if not needed.issubset(prior.columns) or len(prior)!=EXPECTED_N or not prior.slide_id.is_unique or set(prior.model)!={MODEL}:
            raise ValueError('Existing patient results incomplete/mismatched; move file aside to regenerate')
        for fold in range(1,6):
            task=TASKS/f'TaskBCNB_{MODEL}_OuterFold{fold}'
            t=pd.read_csv(task/'dataset.csv',dtype={'slide_id':str})
            s=set(t.loc[t.split=='test','slide_id'])
            q=set(prior.loc[prior.fold==fold,'slide_id'])
            if s!=q: raise ValueError('Cached held-out IDs differ from original fold '+str(fold))
        if not np.isfinite(prior[list(needed-{'model','slide_id'})].to_numpy(float)).all():
            raise ValueError('Nonfinite cached patient results')
    else:
        print('Computing frozen UNI2-only held-out validation; NO training.')
        run_arm(MODEL,1536,cols,name_to_idx,chosen,rcols)
    # Post-hoc analyses use a separate subfolder so initial outputs remain intact.
    OUT = ROOT/'UNI2_only_final_biological_validation'
    final_analysis()
    print('\nALL UNI2-ONLY VALIDATION COMPLETED. No training or new experiments.')
    print('Primary outputs:',OUT)

if __name__=='__main__':
    try: main()
    except Exception:
        traceback.print_exc()
        raise
