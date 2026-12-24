#!/usr/bin/env python3
"""Frozen UNI2-h and ORIGINAL Virchow embeddings for the mathematical cohort.

Run AFTER LungHist700_01_Mathematical_373D.py.
Dependencies: torch, torchvision, timm, safetensors, huggingface_hub, numpy,
pandas, pillow. Use the existing CUDA-enabled environment.
No training; no changes to source images, segmentations or old FM outputs.

Repository use: set BEYOND_PREDICTION_DATA_ROOT to the directory containing
the original input/output structure (see root README). Computational
procedures are retained from the supplied research script. This portable
copy has not been rerun on the historical clinical datasets.
"""
from pathlib import Path
import gc
import os
import json
import hashlib
from collections import Counter
import numpy as np
import pandas as pd
from PIL import Image
import torch

HOME = Path(os.environ.get("BEYOND_PREDICTION_DATA_ROOT", ".")).expanduser().resolve()
ROOT = HOME / "LungHist700"
MATH = ROOT / "Beyond_Prediction" / "Mathematical"
OUT = ROOT / "Beyond_Prediction" / "Foundation_Models"
SEG_ROOT = HOME / "seg_LungHist700_NEW" / "ROIs"
PATCH_ROOT = ROOT / "dataset" / "all_patches"

MODELS = ("UNI2-h", "Virchow")
DIMS = {"UNI2-h": 1536, "Virchow": 2560}
REPOS = {"UNI2-h": "MahmoodLab/UNI2-h", "Virchow": "paige-ai/Virchow"}
LOCAL_DIRS = {
    "UNI2-h": Path(os.environ["BP_UNI2_CHECKPOINT_DIR"]).expanduser()
              if os.environ.get("BP_UNI2_CHECKPOINT_DIR") else None,
    "Virchow": Path(os.environ["BP_VIRCHOW_CHECKPOINT_DIR"]).expanduser()
               if os.environ.get("BP_VIRCHOW_CHECKPOINT_DIR")
               else HOME / "lung_cancer" / "virchow",
}
# Set LOCAL_DIRS["UNI2-h"] to a directory containing official config.json and
# weights if available. Otherwise the existing authenticated HF cache is used.
BATCH_PATCHES = 4  # 16 tiles per inference batch; reduce to 1 if needed.
TILE = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PRECISION = "bf16_cuda_fp32_cpu" if DEVICE.type=="cpu" or torch.cuda.is_bf16_supported() else "fp16_cuda"
OLD = ROOT / "FM_Embeddings_CONCH_Virchow"
REUSE_PRIOR_VIRCHOW = False  # Enable only if old config/software are known to be unchanged.

def stamp(p):
    s=p.stat()
    return s.st_size,s.st_mtime_ns

def atomic_npy(path,a):
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f,a,allow_pickle=False)
    os.replace(tmp,path)

def valid_cache(path,shape):
    try:
        x=np.load(path,allow_pickle=False)
        if x.shape==shape and np.isfinite(x).all():
            return x.astype(np.float32,copy=False)
    except Exception:
        pass
    return None

def resolve_model(name):
    """Use original checkpoint and configuration, never another backbone."""
    local=LOCAL_DIRS[name]
    if local is not None:
        local=Path(local)
        weights=next((local/f for f in ("model.safetensors","pytorch_model.bin") if (local/f).is_file()),None)
        if weights is not None:
            cfg=local/"config.json"
            if not cfg.is_file():
                raise FileNotFoundError(f"Local checkpoint found, but configuration missing: {cfg}. Restore original config.json.")
            return cfg,weights
    from huggingface_hub import hf_hub_download
    try:
        from huggingface_hub.errors import EntryNotFoundError
    except ImportError:
        from huggingface_hub.utils import EntryNotFoundError
    repo=REPOS[name]
    # Prefer a fully cached snapshot, then allow an authenticated download.
    last=None
    for offline in (True,False):
        try:
            cfg=Path(hf_hub_download(repo,"config.json",local_files_only=offline))
            revision=cfg.parent.name
            for fn in ("model.safetensors","pytorch_model.bin"):
                try:
                    ck=Path(hf_hub_download(repo,fn,revision=revision,local_files_only=offline))
                    return cfg,ck
                except EntryNotFoundError as e:
                    last=e
            if last is not None:
                raise last
        except Exception as e:
            last=e
    raise RuntimeError(f"Cannot resolve {repo}. Check approved HF access, login and checkpoint files.") from last

def load_model(name,cfg,ckpt):
    import timm
    from timm.layers import SwiGLUPacked
    from timm.data import resolve_data_config,create_transform
    from safetensors.torch import load_file
    kwargs=dict(mlp_layer=SwiGLUPacked,act_layer=torch.nn.SiLU)
    if name=="UNI2-h":
        kwargs.update(img_size=224,patch_size=14,depth=24,num_heads=24,
                      init_values=1e-5,embed_dim=1536,mlp_ratio=2.66667*2,
                      num_classes=0,no_embed_class=True,reg_tokens=8,dynamic_img_size=True)
    model=timm.create_model("local-dir:"+str(cfg.parent),pretrained=False,**kwargs)
    if ckpt.suffix==".safetensors":
        state=load_file(str(ckpt),device="cpu")
    else:
        state=torch.load(str(ckpt),map_location="cpu",weights_only=True)
    model.load_state_dict(state,strict=True)
    del state
    transform=create_transform(**resolve_data_config(model.pretrained_cfg,model=model),is_training=False)
    return model.eval().requires_grad_(False).to(DEVICE),transform

def source_ok(r):
    """Math and FM must describe the same unchanged source files."""
    try:
        rel=Path(r.patch_id)
        p=PATCH_ROOT/rel
        d=SEG_ROOT/rel.with_suffix("")/(rel.stem+".dat")
        if not d.is_file():
            return "MISSING_SEGMENTATION"
        if not p.is_file():
            return "MISSING_IMAGE"
        if stamp(p)!=(int(r.file_size),int(r.mtime_ns)) or stamp(d)!=(int(r.seg_size),int(r.seg_mtime_ns)):
            return "SOURCE_CHANGED_RERUN_MATH"
        return "OK"
    except Exception:
        return "SOURCE_CHECK_ERROR"

def tile_batch(r,transform):
    p=PATCH_ROOT/Path(r.patch_id)
    with Image.open(p) as source:
        im=source.convert("RGB")
        if im.size!=(512,512):
            raise ValueError(f"Unexpected patch size {im.size}")
        return [transform(im.crop((x,y,x+TILE,y+TILE)))
                for y in (0,TILE) for x in (0,TILE)]

@torch.inference_mode()
def encode(model,name,tensors):
    precision=torch.bfloat16 if PRECISION=="bf16_cuda_fp32_cpu" else torch.float16
    with torch.autocast(device_type=DEVICE.type,dtype=precision,enabled=DEVICE.type=="cuda"):
        x=torch.stack(tensors).to(DEVICE)
        if name=="Virchow":
            z=model.forward_features(x)
            if z.ndim!=3 or tuple(z.shape[1:])!=(257,1280):
                raise ValueError(f"Unexpected Virchow token shape {tuple(z.shape)}")
            z=torch.cat([z[:,0],z[:,1:].mean(1)],dim=1)
        else:
            z=model(x)
    arr=z.float().cpu().numpy()
    if arr.shape!=(len(tensors),DIMS[name]) or not np.isfinite(arr).all():
        raise ValueError(f"Invalid {name} embeddings: {arr.shape}")
    return arr

def prior_virchow_cache(name,ckpt,cfg):
    if not REUSE_PRIOR_VIRCHOW or name!="Virchow" or PRECISION!="bf16_cuda_fp32_cpu" or DEVICE.type!="cuda":
        return None
    expected=HOME/"lung_cancer"/"virchow"/"model.safetensors"
    if ckpt!=expected or not cfg.exists():
        return None
    # Exact signature from the user's previous verified lung FM script.
    s=ckpt.stat()
    old_cfg=dict(model=name,checkpoint=str(ckpt),checkpoint_size=s.st_size,
                 checkpoint_mtime=s.st_mtime_ns,tile=TILE,policy="edge_cover_v1",
                 precision="bf16_cuda_fp32_cpu",dimensions=2560,
                 architecture="official_virchow_config_v1")
    sig=hashlib.sha256(json.dumps(old_cfg,sort_keys=True).encode()).hexdigest()[:16]
    folder=OLD/name/"cache"/sig
    try:
        if json.loads((folder/"config.json").read_text())==old_cfg:
            return folder
    except Exception:
        pass
    return None

def extract(meta,name):
    import timm
    cfg,ckpt=resolve_model(name)
    size,mtime=stamp(ckpt)
    config=dict(model=name,repo=REPOS[name],checkpoint=str(ckpt),checkpoint_size=size,
                checkpoint_mtime=mtime,config_sha256=hashlib.sha256(cfg.read_bytes()).hexdigest(),
                tile=256,tiling="four nonoverlapping 256x256 tiles per original patch",
                pooling="mean of four tile embeddings",precision=PRECISION,
                actual_device=DEVICE.type,torch=str(torch.__version__),timm=timm.__version__,
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),dim=DIMS[name])
    signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:16]
    folder=OUT/name
    cache=folder/"cache"/signature
    cache.mkdir(parents=True,exist_ok=True)
    (cache/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    prior=prior_virchow_cache(name,ckpt,cfg)
    if prior:
        print("Checking prior Virchow tile cache:",prior)
    shape=(4,DIMS[name])
    X=np.full((len(meta),DIMS[name]),np.nan,np.float32)
    statuses=["PENDING"]*len(meta)
    errors=[""]*len(meta)
    model=transform=None
    pending=[]
    def accept(i,a,status):
        X[i]=a.mean(axis=0,dtype=np.float32)
        statuses[i]=status
    def process_batch(items):
        nonlocal model,transform
        if not items:
            return
        if model is None:
            model,transform=load_model(name,cfg,ckpt)
        tensors=[]; valid=[]
        for i,r,dst in items:
            try:
                ts=tile_batch(r,transform)
                tensors.extend(ts); valid.append((i,r,dst))
            except Exception as e:
                statuses[i]="IMAGE_ERROR"; errors[i]=repr(e)
        if not valid:
            return
        # A model/architecture/GPU failure is not a bad image. Stop and resume.
        z=encode(model,name,tensors)
        for j,(i,r,dst) in enumerate(valid):
            status=source_ok(r)
            if status!="OK":
                statuses[i]=status
                continue
            a=z[4*j:4*(j+1)]
            atomic_npy(dst,a)
            accept(i,a,"EXTRACTED")
    for i,r in enumerate(meta.itertuples(index=False)):
        status=source_ok(r)
        if status!="OK":
            statuses[i]=status
            continue
        key=hashlib.sha256(f"{r.patch_id}|{r.file_size}|{r.mtime_ns}".encode()).hexdigest()
        dst=cache/(key+".npy")
        a=valid_cache(dst,shape)
        if a is not None:
            accept(i,a,"CACHED")
        else:
            a=valid_cache(prior/(key+".npy"),shape) if prior else None
            if a is not None:
                atomic_npy(dst,a); accept(i,a,"REUSED_PRIOR_VIRCHOW")
            else:
                pending.append((i,r,dst))
                if len(pending)>=BATCH_PATCHES:
                    process_batch(pending); pending=[]
        if (i+1)%100==0:
            print(f"{name}: {i+1}/{len(meta)} | {dict(Counter(statuses[:i+1]))}",flush=True)
    process_batch(pending)
    # Recheck input metadata before publishing matrices.
    for i,r in enumerate(meta.itertuples(index=False)):
        status=source_ok(r)
        if status!="OK":
            statuses[i]=status; X[i]=np.nan
    result=meta[["patch_id","math_row"]].copy()
    result["status"]=statuses; result["error"]=errors
    result.to_csv(folder/"extraction_audit.csv",index=False)
    atomic_npy(folder/"patch_embeddings.npy",X)
    (folder/"extraction_config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    print(name, X.shape,dict(Counter(statuses)),flush=True)
    del model,transform
    gc.collect()
    if DEVICE.type=="cuda":
        torch.cuda.empty_cache()
    return X

def main():
    if MODELS!=("UNI2-h","Virchow"):
        raise ValueError("Keep both prespecified models for the common cohort.")
    if not (MATH/"patch_metadata.csv").is_file():
        raise FileNotFoundError("Run the mathematical extraction script first.")
    OUT.mkdir(parents=True,exist_ok=True)
    meta=pd.read_csv(MATH/"patch_metadata.csv",dtype={"patient_id":str,"patch_id":str},keep_default_na=False)
    math=np.load(MATH/"math_373D.npy",allow_pickle=False)
    if math.shape!=(len(meta),373) or not np.isfinite(math).all() or meta.patch_id.duplicated().any():
        raise ValueError("Invalid mathematical matrix or manifest")
    if not np.array_equal(meta.math_row.to_numpy(),np.arange(len(meta))):
        raise ValueError("Mathematical row alignment error")
    if not len(meta):
        raise ValueError("Empty eligible cohort")
    print("Device:",DEVICE,"| common mathematical patches:",len(meta),flush=True)
    if DEVICE.type=="cpu":
        print("WARNING: CUDA unavailable. CPU extraction may be very slow.")
    matrices={n:extract(meta,n) for n in MODELS}
    common=np.logical_and.reduce([np.isfinite(matrices[n]).all(axis=1) for n in MODELS])
    common &= np.array([source_ok(r)=="OK" for r in meta.itertuples(index=False)])
    if not common.any():
        raise RuntimeError("No common eligible embeddings; inspect extraction audits.")
    final=OUT/"Aligned"
    final.mkdir(exist_ok=True)
    aligned=meta.loc[common].copy().reset_index(drop=True)
    aligned["aligned_row"]=np.arange(len(aligned))
    aligned.to_csv(final/"patch_metadata.csv",index=False)
    atomic_npy(final/"math_373D.npy",math[common])
    for n in MODELS:
        atomic_npy(final/(n+"_embeddings.npy"),matrices[n][common])
    (final/"feature_names.json").write_bytes((MATH/"feature_names.json").read_bytes())
    excluded=meta.loc[~common,["patch_id","superclass","image_key","patient_id","math_row"]]
    excluded.to_csv(final/"excluded_from_common_cohort.csv",index=False)
    summary={"patches":len(aligned),"excluded_after_math":int((~common).sum()),
             "patches_by_class":aligned.superclass.value_counts().to_dict(),
             "original_images_by_class":aligned.groupby("superclass").image_key.nunique().to_dict(),
             "patients_with_known_id":int(aligned.loc[aligned.patient_id.ne(""),"patient_id"].nunique()),
             "unmatched_patient_patches":int(aligned.patient_id.eq("").sum()),
             "counts_by_class_and_resolution":aligned.groupby(["superclass","resolution"]).size().rename("n").reset_index().to_dict("records")}
    (final/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)
    print("Aligned outputs:",final)
    if summary["unmatched_patient_patches"]:
        print("WARNING: resolve missing patient IDs before creating patient-disjoint folds.")
    if summary["excluded_after_math"]:
        print("WARNING: inspect exclusion audit; rerun extraction if missing or failed inputs can be restored.")

if __name__=="__main__":
    main()
