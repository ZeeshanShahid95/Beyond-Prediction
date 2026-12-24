#!/usr/bin/env python3
"""LungHist700: four fixed nnMIL arms, five patient-disjoint outer folds.
Run after both extraction scripts, in the existing BCNB nnMIL environment.
Requires numpy pandas scikit-learn h5py torch and the existing nnMIL installation.
No encoder training, no hyperparameter search, no changes to BCNB outputs.

Repository use: set BEYOND_PREDICTION_DATA_ROOT to the directory containing
the original input/output structure (see root README). Computational
procedures are retained from the supplied research script. This portable
copy has not been rerun on the historical clinical datasets.
"""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
                             balanced_accuracy_score, f1_score)

HOME = Path(os.environ.get("BEYOND_PREDICTION_DATA_ROOT", ".")).expanduser().resolve()
BASE = HOME / "LungHist700" / "Beyond_Prediction"
INPUT = BASE / "Foundation_Models" / "Aligned"
OUT = BASE / "nnMIL_5Fold"
RESULTS = HOME / "nnMIL_results"
SEED = 43
N_FOLDS = 5
RUN_TRAINING = True
ARMS = {"UNI2h": ("UNI2-h",1536,False),
        "UNI2h_Math373": ("UNI2-h",1536,True),
        "Virchow": ("Virchow",2560,False),
        "Virchow_Math373": ("Virchow",2560,True)}
CLASS_NAMES = {0:"aca",1:"scc",2:"nor"}

def require(condition,message):
    if not condition:
        raise RuntimeError(message)

def load_inputs():
    meta=pd.read_csv(INPUT/"patch_metadata.csv",dtype={"patient_id":str,"patch_id":str,
                     "image_key":str},keep_default_na=False)
    needed={"patch_id","patient_id","image_key","resolution","superclass","label","aligned_row"}
    require(needed.issubset(meta),f"Missing columns: {needed-set(meta)}")
    require(len(meta)>0 and meta.patch_id.is_unique,"Empty or duplicate patch manifest")
    require(np.array_equal(meta.aligned_row.to_numpy(),np.arange(len(meta))),"Row order mismatch")
    meta["patient_id"]=meta.patient_id.str.strip()
    require(meta.patient_id.ne("").all(),"Missing patient identifiers; stop before splitting")
    require(meta.image_key.ne("").all(),"Missing original image identifiers")
    require(set(meta.label)=={0,1,2},"Expected three labels")
    require((meta.label.map(CLASS_NAMES)==meta.superclass).all(),"Inconsistent class labels")
    require(set(meta.resolution).issubset({"20x","40x"}),"Unexpected magnification")
    for col in ("patient_id","label","resolution"):
        require(meta.groupby("image_key")[col].nunique().max()==1,
                f"Inconsistent {col} within image_key")
    math=np.load(INPUT/"math_373D.npy",allow_pickle=False)
    mats={name:np.load(INPUT/(name+"_embeddings.npy"),allow_pickle=False)
          for name in ("UNI2-h","Virchow")}
    for name,x,dim in [("math",math,373),("UNI2-h",mats["UNI2-h"],1536),
                       ("Virchow",mats["Virchow"],2560)]:
        require(x.shape==(len(meta),dim) and np.isfinite(x).all(),f"Invalid {name} matrix")
    names=json.loads((INPUT/"feature_names.json").read_text())
    require(len(names)==373 and len(set(names))==373,"Invalid mathematical feature names")
    return meta,math,mats

def build_inventory(meta):
    bags=meta.groupby("image_key",sort=True).agg(patient_id=("patient_id","first"),
         label=("label","first"),resolution=("resolution","first"),n_patches=("patch_id","size")).reset_index()
    # Stable safe file names; do not merge normal and cancer images from one patient.
    bags["slide_id"]=["LH_"+hashlib.sha256(s.encode()).hexdigest()[:20] for s in bags.image_key]
    require(bags.slide_id.is_unique,"Slide identifier collision")
    return bags

def complete_classes(bags,idx):
    return set(bags.iloc[idx].label)=={0,1,2}

def constrained_outer_folds(bags):
    """Fallback: assign entire patients using integer optimization.

    Hard constraints: each patient assigned once, each fold contains each class.
    Objective: balance original-image class counts and patient counts.
    Uses metadata only, never embeddings, probabilities or trained models.
    """
    try:
        from scipy.optimize import milp, Bounds, LinearConstraint
        from scipy.sparse import lil_matrix
    except ImportError as exc:
        raise RuntimeError("No valid stratified group split found. Install scipy>=1.9 "
                           "in the existing environment for the constrained fallback.") from exc
    patients, group_index=np.unique(bags.patient_id.to_numpy(),return_inverse=True)
    p=len(patients); k=N_FOLDS
    counts=np.zeros((p,3),dtype=float)
    np.add.at(counts,(group_index,bags.label.to_numpy(int)),1)
    # Three per-class image counts plus patient count.
    weights=np.column_stack([counts,np.ones(p)])
    targets=weights.sum(axis=0)/k
    nbin=p*k; ndev=4*k; nv=nbin+ndev
    nr=p+3*k+8*k
    A=lil_matrix((nr,nv),dtype=float);lo=np.full(nr,-np.inf);hi=np.full(nr,np.inf)
    row=0
    for j in range(p):
        A[row,j*k:(j+1)*k]=1;lo[row]=hi[row]=1;row+=1
    for f in range(k):
        for c in range(3):
            A[row,np.arange(p)*k+f]=(counts[:,c]>0).astype(float);lo[row]=1;row+=1
        for c in range(4):
            col=np.arange(p)*k+f;dev=nbin+4*f+c
            # |fold_total - target| <= deviation
            A[row,col]=weights[:,c];A[row,dev]=-1;hi[row]=targets[c];row+=1
            A[row,col]=-weights[:,c];A[row,dev]=-1;hi[row]=-targets[c];row+=1
    objective=np.r_[np.zeros(nbin),np.tile(1/np.maximum(targets,1),k)]
    integrality=np.r_[np.ones(nbin,dtype=int),np.zeros(ndev,dtype=int)]
    upper=np.r_[np.ones(nbin),np.full(ndev,np.inf)]
    result=milp(objective,integrality=integrality,bounds=Bounds(np.zeros(nv),upper),
                constraints=LinearConstraint(A.tocsr(),lo,hi),
                options={"time_limit":30.0,"mip_rel_gap":0.05})
    if result.x is None:
        raise RuntimeError(f"Constrained patient split could not find a feasible solution: {result.message}. "
                           "Share patient_class_support.csv; do not use patch-level splitting.")
    binary=result.x[:nbin].reshape(p,k)
    require(np.allclose(binary,np.rint(binary),atol=1e-5) and
            np.allclose(binary.sum(axis=1),1,atol=1e-5),"Noninteger/incomplete patient assignment")
    assigned=binary.argmax(axis=1)[group_index]
    buckets=[np.flatnonzero(assigned==f) for f in range(k)]
    require(all(complete_classes(bags,idx) for idx in buckets),"Constrained solver returned a class-incomplete fold")
    return buckets

def make_splits(bags):
    y=bags.label.to_numpy(); group=bags.patient_id.to_numpy()
    require(bags.patient_id.nunique()>=N_FOLDS,"Too few patients for five folds")
    support=bags.groupby("label").patient_id.nunique().reindex([0,1,2],fill_value=0)
    print("Independent patients represented per class:",support.to_dict(),flush=True)
    require((support>=N_FOLDS).all(),f"Five class-complete folds impossible: patient support {support.to_dict()}")
    # Try fixed, reproducible candidate seeds before any model is trained.
    # Accept the first allocation with all classes in every outer test fold.
    buckets=None; selected_seed=None
    for seed in range(SEED,SEED+256):
        outer=StratifiedGroupKFold(n_splits=N_FOLDS,shuffle=True,random_state=seed)
        candidate=[test for _,test in outer.split(bags,y,group)]
        if all(complete_classes(bags,idx) for idx in candidate):
            buckets=candidate;selected_seed=seed;break
    if buckets is None:
        print("No class-complete allocation in 256 seeds; using constrained patient assignment.",flush=True)
        buckets=constrained_outer_folds(bags)
        method="constrained_integer_assignment"
    else:
        method="stratified_group_kfold_first_class_complete"
    print("Split method:",method,"| selected seed:",selected_seed,flush=True)
    require(sorted(np.concatenate(buckets).tolist())==list(range(len(bags))),"Outer test coverage mismatch")
    # Rotate one other complete outer bucket as validation (3 train, 1 val, 1 test).
    # Validation stays within the outer-training set and is independent of its test patients.
    rows=[]
    for f in range(N_FOLDS):
        test=buckets[f];va=buckets[(f+1)%N_FOLDS]
        tr=np.sort(np.concatenate([buckets[j] for j in range(N_FOLDS) if j not in {f,(f+1)%N_FOLDS}]))
        sets=[set(group[z]) for z in (tr,va,test)]
        require(not any(sets[i]&sets[j] for i,j in ((0,1),(0,2),(1,2))),"Patient leakage")
        for split,idx in (("train",tr),("val",va),("test",test)):
            require(complete_classes(bags,idx),f"Fold {f+1} {split} lacks a class")
            d=bags.iloc[idx].copy();d["fold"]=f+1;d["split"]=split;rows.append(d)
    result=pd.concat(rows,ignore_index=True)
    result.attrs.update(split_method=method,split_seed=selected_seed)
    return result

def write_bag(p,x):
    import h5py
    x=np.asarray(x,dtype=np.float32)
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        with h5py.File(p,"r") as f:
            require("features" in f and np.array_equal(f["features"][:],x),f"Stale bag {p}")
        return
    temp=p.with_suffix(".partial.h5")
    with h5py.File(temp,"w") as f:
        f.create_dataset("features",data=x,compression="gzip",compression_opts=1)
    os.replace(temp,p)

def save_checked_csv(p,d):
    wanted=d.to_csv(index=False,lineterminator="\n")
    if p.exists():
        require(p.read_text(encoding="utf-8")==wanted,f"Previously saved metadata changed: {p}")
    else:
        p.write_text(wanted,encoding="utf-8")

def prepare():
    meta,math,mats=load_inputs()
    bags=build_inventory(meta)
    OUT.mkdir(parents=True,exist_ok=True)
    support=bags.groupby("label").agg(images=("slide_id","size"),patients=("patient_id","nunique"),patches=("n_patches","sum")).reset_index()
    support.to_csv(OUT/"patient_class_support.csv",index=False)
    print(support.to_string(index=False),flush=True)
    splits=make_splits(bags)
    save_checked_csv(OUT/"bag_manifest.csv",bags)
    save_checked_csv(OUT/"fold_assignments.csv",splits)
    audit=splits.groupby(["fold","split","label","resolution"]).agg(
        images=("slide_id","size"),patients=("patient_id","nunique"),patches=("n_patches","sum")).reset_index()
    audit.to_csv(OUT/"split_audit.csv",index=False)
    patient_labels=bags.groupby("patient_id").label.nunique()
    print("Images:",len(bags),"Patients:",len(patient_labels),"Patches:",len(meta),
          "Patients with mixed image labels:",int((patient_labels>1).sum()))
    print(bags.groupby(["label","resolution"]).agg(images=("slide_id","size"),
          patients=("patient_id","nunique"),patches=("n_patches","sum")).to_string())
    print(audit.to_string(index=False))
    patch_records=[]
    for image,g in meta.groupby("image_key",sort=True):
        r=bags.loc[bags.image_key.eq(image)].iloc[0]
        idx=g.aligned_row.to_numpy(dtype=int)
        for arm,(name,dim,fuse) in ARMS.items():
            x=mats[name][idx]
            if fuse:x=np.concatenate([x,math[idx]],axis=1)
            require(x.shape==(len(idx),dim+373*int(fuse)),"Bag shape mismatch")
            write_bag(OUT/("features_"+arm)/(r.slide_id+".h5"),x)
        for k,i in enumerate(idx):
            patch_records.append(dict(slide_id=r.slide_id,aligned_row=int(i),row_in_bag=k,
                                       patch_id=meta.iloc[i].patch_id))
    save_checked_csv(OUT/"patch_alignment.csv",pd.DataFrame(patch_records))
    # Stable namespace for nnMIL's global output directory; incompatible reruns stop above.
    digest=hashlib.sha256(splits.to_csv(index=False).encode())
    for a in (math,mats["UNI2-h"],mats["Virchow"]):
        digest.update(np.ascontiguousarray(a).tobytes())
    sig=digest.hexdigest()[:12]
    config=dict(signature=sig,seed=SEED,arms=ARMS,classes=CLASS_NAMES,
                evaluation_unit="original image",split_unit="patient",
                feature_fusion="raw concatenation, as in BCNB nnMIL protocol",
                validation="next class-complete outer bucket, within outer training set",
                split_method=splits.attrs["split_method"],split_seed=splits.attrs["split_seed"])
    (OUT/"run_config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    return bags,splits,sig

def run(args,log):
    print("COMMAND:",subprocess.list2cmdline(args),flush=True)
    with log.open("w",encoding="utf-8") as f:
        p=subprocess.Popen(args,cwd=str(HOME),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                           text=True,errors="replace",bufsize=1)
        for line in p.stdout:
            print(line,end="",flush=True);f.write(line);f.flush()
        if p.wait():raise RuntimeError(f"nnMIL failed; see {log}")

def task_for(arm,fold,splits,sig):
    taskid=f"TaskLungHistBeyond_{sig}_{arm}_OuterFold{fold}"
    folder=OUT/"tasks"/taskid;folder.mkdir(parents=True,exist_ok=True)
    d=splits.loc[splits.fold.eq(fold),["slide_id","patient_id","split","label"]]
    save_checked_csv(folder/"dataset.csv",d)
    config=dict(dataset_id=taskid,dataset_name=f"LungHist700 {arm} fold {fold}",
                task_type="classification",labels={str(k):v for k,v in CLASS_NAMES.items()},
                feature_dir=str((OUT/("features_"+arm)).resolve()),
                clinical_dir=str((folder/"dataset.csv").resolve()),metric="auc",
                evaluation_setting="official_split",seed=SEED+fold)
    p=folder/"dataset.json"
    if p.exists():require(json.loads(p.read_text())==config,"Existing nnMIL task differs")
    else:p.write_text(json.dumps(config,indent=2),encoding="utf-8")
    return folder

def train(arm,fold,task):
    plan=task/"dataset_plan.json"
    if not plan.exists():
        run([sys.executable,"-u","-m","nnMIL.run.nnMIL_plan_experiment","-d",str(task),
             "--seed",str(SEED+fold)],OUT/f"{arm}_fold{fold}_plan.log")
    obj=json.loads(plan.read_text())
    require(obj.get("evaluation_setting")=="official_split","nnMIL planner changed protocol")
    res=RESULTS/task.name/"nnmil"/"official_split"
    ckpt=res/"best_nnmil.pth";pred=res/"results_nnmil.csv"
    if not ckpt.exists() and not pred.exists():
        run([sys.executable,"-u","-m","nnMIL.run.nnMIL_run_training",str(task),"simple_mil","None"],
            OUT/f"{arm}_fold{fold}_train.log")
    require(ckpt.is_file() and pred.is_file(),f"Incomplete model outputs: {res}; inspect before rerunning")
    return res

def metrics(y,p):
    z=p.argmax(axis=1)
    return dict(roc_auc_macro=roc_auc_score(y,p,multi_class="ovr",average="macro",labels=[0,1,2]),
                pr_auc_macro=average_precision_score(np.eye(3)[y],p,average="macro"),
                accuracy=accuracy_score(y,z),balanced_accuracy=balanced_accuracy_score(y,z),
                f1_macro=f1_score(y,z,average="macro",labels=[0,1,2],zero_division=0))

def evaluate(arm,fold,task,res):
    truth=pd.read_csv(task/"dataset.csv",dtype={"slide_id":str,"patient_id":str})
    truth=truth.loc[truth.split.eq("test"),["slide_id","patient_id","label"]]
    saved=pd.read_csv(res/"results_nnmil.csv",dtype={"slide_id":str})
    cols=[f"probability_class_{j}" for j in range(3)]
    require(set(["slide_id","label"]+cols).issubset(saved),
            f"nnMIL did not export three probability columns; inspect {res/'results_nnmil.csv'}")
    require(saved.slide_id.is_unique and set(saved.slide_id)==set(truth.slide_id),"Test IDs differ")
    d=truth.merge(saved[["slide_id","label"]+cols],on="slide_id",validate="one_to_one",suffixes=("","_saved"))
    require(np.array_equal(d.label,d.label_saved),"Test labels differ")
    p=d[cols].to_numpy(float)
    require(np.isfinite(p).all() and np.min(p)>=0 and np.max(p)<=1 and np.allclose(p.sum(1),1,atol=2e-4),
            "Invalid multiclass probabilities")
    y=d.label.to_numpy(int);d["model"]=arm;d["fold"]=fold;d["prediction"]=p.argmax(1)
    d.to_csv(OUT/f"{arm}_fold{fold}_test_predictions.csv",index=False)
    return dict(model=arm,fold=fold,n_test=len(y),**metrics(y,p)),d

def main():
    import torch
    require((HOME/"nnMIL").is_dir(),f"Existing nnMIL repository not found under {HOME}")
    require(torch.cuda.is_available(),"Activate existing CUDA nnMIL environment")
    bags,splits,sig=prepare()
    if not RUN_TRAINING:
        print("Audit complete. Set RUN_TRAINING=True to start training.");return
    rows=[];preds=[];registry=[]
    for fold in range(1,6):
        for arm in ARMS:
            task=task_for(arm,fold,splits,sig)
            result=train(arm,fold,task)
            row,d=evaluate(arm,fold,task,result)
            rows.append(row);preds.append(d)
            registry.append(dict(model=arm,fold=fold,task=str(task),result=str(result)))
            pd.DataFrame(rows).to_csv(OUT/"fold_metrics_partial.csv",index=False)
            print(row,flush=True);torch.cuda.empty_cache()
    tab=pd.DataFrame(rows);tab.to_csv(OUT/"fold_metrics.csv",index=False)
    oof=pd.concat(preds,ignore_index=True)
    require(not oof.duplicated(["model","slide_id"]).any() and len(oof)==len(bags)*4,"OOF coverage error")
    oof.to_csv(OUT/"oof_predictions.csv",index=False)
    keys=["roc_auc_macro","pr_auc_macro","accuracy","balanced_accuracy","f1_macro"]
    summary=tab.groupby("model")[keys].agg(["mean","std"])
    summary.to_csv(OUT/"five_fold_summary.csv")
    paired=[]
    for base in ("UNI2h","Virchow"):
        a=tab.loc[tab.model.eq(base)].set_index("fold")[keys]
        b=tab.loc[tab.model.eq(base+"_Math373")].set_index("fold")[keys]
        for metric in keys:
            diff=b[metric]-a[metric]
            paired.append(dict(model=base,metric=metric,mean_fusion_minus_fm=diff.mean(),sd=diff.std(ddof=1)))
    pd.DataFrame(paired).to_csv(OUT/"fusion_differences.csv",index=False)
    pd.DataFrame(registry).to_csv(OUT/"trained_models.csv",index=False)
    print(summary.to_string());print("Saved:",OUT)

if __name__=="__main__":
    main()
