#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BCNB HER2: exact patch-aligned UNI(1024)+nuclear(373) early fusion, nnMIL 5-fold.
Run in Spyder (F5) with tia_new. Existing UNI-only checkpoints are untouched.
Nonfinite nuclear descriptors use fixed zero filling; no fabricated patch matches or changes to the five fixed patient splits.
The feature table and UNI .pt files must expose matching patch identifiers.

Repository use: set BEYOND_PREDICTION_DATA_ROOT to the directory containing
the original input/output structure (see root README). Computational
procedures are retained from the supplied research script. This portable
copy has not been rerun on the historical clinical datasets.
"""
from pathlib import Path
import os, sys, json, re, subprocess, traceback
import numpy as np
import pandas as pd
import h5py
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, balanced_accuracy_score, f1_score

HOME = Path(os.environ.get("BEYOND_PREDICTION_DATA_ROOT", ".")).expanduser().resolve()
BASE = HOME / 'RGB_UNI' / 'BCNB_nnMIL_UNI_373D'
UNI_DIR = HOME / 'RGB_UNI' / 'BCNB_256_UNI_features'
PATCH_CSV = HOME / 'seg_bcnb_paper_patches' / 'BCNB_373D_Features_Final' / 'patch_features_373d.csv'
WSI_CSV = HOME / 'RGB_UNI' / 'BCNB_fixed_patient_5fold' / 'wsi_fold_assignments.csv'
OLD_TASKS = BASE / 'nnMIL_fixed_outer5_tasks'
OUT = BASE / 'nnMIL_UNI373D_PatchFusion_5fold'
BAGS = OUT / 'features_1397d'
TASKS = OUT / 'tasks'
RESULTS = HOME / 'nnMIL_results'
SEED = 43
EXPECTED_PATIENTS = 1058
EXPECTED_POS = 277
EXPECTED_UNI_PATCHES = 76578
EXPECTED_MATCHED = 76409


def norm_id(v):
    if pd.isna(v):
        raise ValueError('Null identifier')
    s = str(v).strip()
    return s[:-2] if s.endswith('.0') else s


def norm_patch(v):
    """Normalize only trivial filename/extension differences; never infer coordinates/order."""
    if pd.isna(v):
        raise ValueError('Null patch identifier')
    s = str(v).strip().replace('\\', '/')
    s = s.rsplit('/', 1)[-1]
    return Path(s).stem.lower()


def run(args, logfile):
    print('\nCOMMAND:', subprocess.list2cmdline(args), flush=True)
    with logfile.open('w', encoding='utf-8') as fh:
        p = subprocess.Popen(args, cwd=str(HOME), stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, errors='replace', bufsize=1)
        for line in p.stdout:
            print(line, end='', flush=True)
            fh.write(line)
            fh.flush()
        rc = p.wait()
    if rc:
        raise RuntimeError('Command exited %d; see %s' % (rc, logfile))


def check_setup():
    for p in [PATCH_CSV, WSI_CSV, UNI_DIR, OLD_TASKS, HOME / 'nnMIL']:
        if not p.exists():
            raise FileNotFoundError(p)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available in tia_new.')
    ds = (HOME / 'nnMIL' / 'data' / 'dataset.py').read_text(encoding='utf-8')
    tr = (HOME / 'nnMIL' / 'training' / 'trainers' / 'classification_trainer.py').read_text(encoding='utf-8')
    if "if 'coords' in f else" not in ds or 'num_workers=4' in tr:
        raise RuntimeError('Previously installed nnMIL Windows/feature-only fixes are missing.')


def load_source():
    print('Reading patch descriptors:', PATCH_CSV, flush=True)
    df = pd.read_csv(PATCH_CSV, dtype={'patient_id': str, 'roi_name': str}, low_memory=False)
    required = {'patient_id', 'roi_name'}
    if not required.issubset(df.columns):
        raise ValueError('Patch CSV missing %s' % (required-set(df.columns)))
    exclude = {'patient_id', 'roi_name', 'relative_path', 'n_nuclei'}
    cols = [c for c in df.columns if c not in exclude]
    if len(cols) != 373:
        raise ValueError('Expected 373 descriptor columns; found %d' % len(cols))
    df['wsi_key'] = df['patient_id'].map(norm_id)
    df['patch_key'] = df['roi_name'].map(norm_patch)
    if df.duplicated(['wsi_key', 'patch_key']).any():
        raise ValueError('Duplicate WSI/patch keys in nuclear descriptors')
    # Retain original 373D values. Missing/nonfinite matched descriptors are
    # filled using a fixed, label-independent zero convention, with an audit.
    numeric = df[cols].apply(pd.to_numeric, errors='raise').to_numpy(dtype=np.float32)
    bad = ~np.isfinite(numeric)
    print('Nonfinite nuclear descriptor entries:', int(bad.sum()), flush=True)
    numeric[bad] = 0.0
    df = df[['wsi_key', 'patch_key']].copy()
    df['_row'] = np.arange(len(df), dtype=np.int64)
    wsi = pd.read_csv(WSI_CSV, dtype={'patient_id': str, 'wsi_id': str})
    if not {'wsi_id','patient_id'}.issubset(wsi.columns):
        raise ValueError('WSI assignments lack wsi_id/patient_id')
    wsi['wsi_id'] = wsi['wsi_id'].map(norm_id)
    wsi['patient_id'] = wsi['patient_id'].map(norm_id)
    if wsi['wsi_id'].duplicated().any():
        raise ValueError('Duplicate WSI assignments')
    return df, numeric, wsi, cols


def build_bags():
    BAGS.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / 'fusion_bag_manifest.csv'
    if manifest_path.exists():
        old = pd.read_csv(manifest_path)
        if len(old) == EXPECTED_PATIENTS and all((BAGS / (s+'.h5')).is_file() for s in old.slide_id):
            print('Existing fusion bags found. Checking dimensions and patch counts...', flush=True)
            total = 0
            for row in old.itertuples(index=False):
                with h5py.File(BAGS / (row.slide_id+'.h5'), 'r') as f:
                    shape = f['features'].shape
                if len(shape)!=2 or shape[1]!=1397 or shape[0]!=int(row.n_matched):
                    raise ValueError('Existing bag audit failed for '+row.slide_id)
                total += shape[0]
            if total != EXPECTED_MATCHED:
                raise ValueError('Existing fusion bag total %d != %d' % (total,EXPECTED_MATCHED))
            print('Reusing verified fusion bags:', total, 'patches')
            return old
    src, vals, wsi, cols = load_source()
    print('Patch descriptors:', len(src), '| 373D:', vals.shape, flush=True)
    grouped = {k: g.set_index('patch_key')['_row'] for k,g in src.groupby('wsi_key',sort=False)}
    records = []
    total_uni = total_matched = total_missing = 0
    for i,(pid,g) in enumerate(wsi.groupby('patient_id',sort=True), 1):
        merged = []
        n_uni = n_matched = 0
        for sid in sorted(g['wsi_id']):
            path = UNI_DIR / (sid+'.pt')
            if not path.is_file():
                raise FileNotFoundError(path)
            try:
                obj = torch.load(path, map_location='cpu', weights_only=False)
            except TypeError:
                obj = torch.load(path, map_location='cpu')
            if not isinstance(obj, dict) or 'features' not in obj:
                raise ValueError('Unexpected UNI .pt format: '+str(path))
            x = obj['features']
            if torch.is_tensor(x):
                x = x.detach().cpu().numpy()
            x = np.asarray(x, dtype=np.float32)
            if x.ndim!=2 or x.shape[1]!=1024 or not np.isfinite(x).all():
                raise ValueError('Invalid UNI shape/values in '+str(path))
            # Critical: feature rows must have explicit patch IDs. We must not
            # assume that the 373D CSV and UNI arrays share the same ordering.
            ids = obj.get('patch_ids')
            if ids is None:
                raise ValueError('UNI file has no patch_ids: %s. Exact 373D row alignment cannot be established; stopping rather than guessing.' % path)
            if len(ids)!=len(x):
                raise ValueError('UNI patch_ids length differs from embeddings: '+str(path))
            keys = [norm_patch(v) for v in ids]
            if len(set(keys))!=len(keys):
                raise ValueError('Duplicate UNI patch identifiers in '+str(path))
            if sid not in grouped:
                raise ValueError('No nuclear features for WSI '+sid)
            indices = grouped[sid].reindex(keys)
            mask = indices.notna().to_numpy()
            if not mask.any():
                print('UNI patch examples:', keys[:5]); print('Nuclear patch examples:', grouped[sid].index[:5].tolist())
                raise ValueError('Zero exact patch matches for WSI '+sid)
            row_ids = indices[mask].to_numpy(dtype=np.int64)
            fusion = np.concatenate([x[mask], vals[row_ids]], axis=1)
            if fusion.shape[1]!=1397 or not np.isfinite(fusion).all():
                raise ValueError('Invalid concatenated features: '+sid)
            merged.append(fusion)
            n_uni += len(x)
            n_matched += len(fusion)
        if not merged or n_matched==0:
            raise ValueError('Patient with no matched patches: '+pid)
        bag = np.concatenate(merged,axis=0)
        slide_id = 'BCNB_PAT_'+pid
        target = BAGS/(slide_id+'.h5')
        with h5py.File(target,'w') as f:
            f.create_dataset('features',data=bag,compression='gzip',compression_opts=1)
        records.append({'patient_id':pid,'slide_id':slide_id,'n_uni':n_uni,
                        'n_matched':n_matched,'n_unmatched':n_uni-n_matched})
        total_uni += n_uni; total_matched += n_matched; total_missing += n_uni-n_matched
        if i%100==0 or i==EXPECTED_PATIENTS:
            print('Prepared %d/%d patients | UNI %d | matched %d | unmatched %d' %
                  (i,EXPECTED_PATIENTS,total_uni,total_matched,total_missing),flush=True)
    manifest = pd.DataFrame(records)
    if len(manifest)!=EXPECTED_PATIENTS or total_uni!=EXPECTED_UNI_PATCHES or total_matched!=EXPECTED_MATCHED:
        raise ValueError('Cohort/patch audit differs from prior extraction: patients=%d UNI=%d matched=%d. Inspect before training.' %
                         (len(manifest),total_uni,total_matched))
    manifest.to_csv(manifest_path,index=False)
    print('Fusion bags prepared and audited:', manifest_path)
    return manifest


def create_task(fold, manifest):
    source = OLD_TASKS / ('TaskBCNB_UNI_OuterFold%d' % fold)
    task = TASKS / ('TaskBCNB_UNI373D_OuterFold%d' % fold)
    task.mkdir(parents=True,exist_ok=True)
    original = pd.read_csv(source/'dataset.csv',dtype={'slide_id':str,'patient_id':str})
    if len(original)!=EXPECTED_PATIENTS or original.slide_id.duplicated().any():
        raise ValueError('Invalid original fold CSV: '+str(source))
    if set(original.slide_id)!=set(manifest.slide_id):
        raise ValueError('Fusion patients differ from UNI baseline')
    if int(original.label.sum())!=EXPECTED_POS or set(original.split)!={'train','val','test'}:
        raise ValueError('Fold labels/splits invalid')
    target_csv = task/'dataset.csv'
    if target_csv.exists():
        existing = pd.read_csv(target_csv,dtype={'slide_id':str,'patient_id':str})
        if not existing.equals(original):
            raise ValueError('Existing fusion split differs from UNI-only original: '+str(target_csv))
    else:
        original.to_csv(target_csv,index=False)
    config = json.loads((source/'dataset.json').read_text(encoding='utf-8'))
    config['dataset_id'] = task.name
    config['dataset_name'] = 'BCNB HER2 UNI1024 + patch nuclear373 fold %d' % fold
    config['feature_dir'] = str(BAGS.resolve())
    config['clinical_dir'] = str(target_csv.resolve())
    target_json = task/'dataset.json'
    if target_json.exists():
        existing = json.loads(target_json.read_text(encoding='utf-8'))
        if existing!=config:
            raise ValueError('Existing fusion task config differs: '+str(target_json))
    else:
        target_json.write_text(json.dumps(config,indent=2),encoding='utf-8')
    return task


def plan_train(fold, task):
    plan = task/'dataset_plan.json'
    if not plan.exists():
        run([sys.executable,'-u','-m','nnMIL.run.nnMIL_plan_experiment','-d',str(task),'--seed',str(SEED)],
            OUT/('fold%d_plan.log'%fold))
    with plan.open(encoding='utf-8') as fh:
        obj=json.load(fh)
    if obj.get('evaluation_setting')!='official_split':
        raise ValueError('Fusion plan is not official_split')
    # The nnMIL planner must recognize 1397D and retain original partitions.
    plan_text = json.dumps(obj)
    if '1397' not in plan_text:
        raise ValueError('Planner did not report 1397D; inspect '+str(plan))
    result_dir = RESULTS/task.name/'nnmil'/'official_split'
    checkpoint = result_dir/'best_nnmil.pth'
    predictions = result_dir/'results_nnmil.csv'
    if checkpoint.is_file() and predictions.is_file():
        print('Fold %d: reusing completed fusion nnMIL model' % fold)
    elif checkpoint.exists() or predictions.exists():
        raise RuntimeError('Incomplete fusion training artifacts; not overwriting: '+str(result_dir))
    else:
        run([sys.executable,'-u','-m','nnMIL.run.nnMIL_run_training',str(task),'simple_mil','None'],
            OUT/('fold%d_training.log'%fold))
    if not predictions.is_file() or not checkpoint.is_file():
        raise FileNotFoundError('Missing fusion checkpoint/predictions: '+str(result_dir))
    return predictions


def evaluate(fold, task, prediction_path):
    truth = pd.read_csv(task/'dataset.csv',dtype={'slide_id':str})
    truth = truth[truth.split=='test'].copy()
    pred = pd.read_csv(prediction_path,dtype={'slide_id':str})
    needed={'slide_id','label','probability_class_1'}
    if not needed.issubset(pred.columns):
        raise ValueError('nnMIL predictions missing columns '+str(needed-set(pred.columns)))
    if pred.slide_id.duplicated().any() or set(pred.slide_id)!=set(truth.slide_id):
        raise ValueError('Test predictions do not match fixed fold patients')
    joined = truth[['slide_id','label']].merge(pred[['slide_id','label','probability_class_1']],
                                             on='slide_id',validate='one_to_one',suffixes=('_truth','_pred'))
    if not (joined.label_truth.astype(int)==joined.label_pred.astype(int)).all():
        raise ValueError('nnMIL prediction labels disagree with fixed split')
    y=joined.label_truth.to_numpy(dtype=int)
    p=joined.probability_class_1.to_numpy(dtype=float)
    if not np.isfinite(p).all() or (p<0).any() or (p>1).any():
        raise ValueError('Invalid prediction probabilities')
    z=(p>=0.5).astype(int)
    joined['fold']=fold
    joined['prediction'] = z
    joined.to_csv(OUT/('fold%d_test_predictions.csv'%fold),index=False)
    result={'fold':fold,'n_test':len(y),'roc_auc':roc_auc_score(y,p),
            'pr_auc':average_precision_score(y,p),'accuracy':accuracy_score(y,z),
            'balanced_accuracy':balanced_accuracy_score(y,z),
            'f1_positive':f1_score(y,z,zero_division=0)}
    print('Fold %d | N=%d | AUC=%.4f | PR-AUC=%.4f | F1+=%.4f' %
          (fold,len(y),result['roc_auc'],result['pr_auc'],result['f1_positive']))
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    check_setup()
    manifest = build_bags()
    metrics=[]
    for fold in range(1,6):
        print('\n'+'='*72+'\nFUSION nnMIL FOLD %d / 5\n'%fold+'='*72,flush=True)
        task=create_task(fold,manifest)
        predictions=plan_train(fold,task)
        metrics.append(evaluate(fold,task,predictions))
        pd.DataFrame(metrics).to_csv(OUT/'fold_metrics_partial.csv',index=False)
        torch.cuda.empty_cache()
    table=pd.DataFrame(metrics)
    table.to_csv(OUT/'fold_metrics.csv',index=False)
    summary=pd.DataFrame([{'metric':k,'mean':table[k].mean(),'sd_sample':table[k].std(ddof=1)}
                          for k in ['roc_auc','pr_auc','accuracy','balanced_accuracy','f1_positive']])
    summary.to_csv(OUT/'five_fold_summary.csv',index=False)
    print('\nCOMPLETED FIVE-FOLD UNI1024+NUCLEAR373 nnMIL PATCH-LEVEL FUSION')
    print(summary.to_string(index=False))
    print('UNI-only reference (already completed): ROC-AUC 0.736276 +/- 0.043487')
    print('Results:',OUT)

if __name__=='__main__':
    try:
        main()
    except Exception:
        print('\nSTOPPED SAFELY. Existing UNI-only models and patient splits were not changed.')
        traceback.print_exc()
        raise
