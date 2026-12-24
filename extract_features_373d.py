#!/usr/bin/env python3
"""Reference implementation of 373-dimensional nuclear descriptors.

Associated manuscript:
    Beyond Prediction: Mathematical Insights into Pathology Foundation Models

This script computes the documented descriptors from exported nuclear
segmentations. Numerical equivalence to the historical cached features
used in the manuscript has not been established.

Dependencies: Python 3.10+, numpy, pandas, scipy.
Install: python -m pip install numpy pandas scipy

Example (all discovered ROI directories):
    python extract_features_373d.py --root ROIs --out features

Example (audit against an explicit expected-patch manifest):
    python extract_features_373d.py --root ROIs --out features --mapping mapping.csv

Input structure:
    ROIs/<wsi_id>/<patch_stem>/nuclei.csv
    ROIs/<wsi_id>/<patch_stem>/contours.json  (optional)

Nuclear tables require centroid coordinates and class labels (1–5).
Geometry columns are optional; unavailable measurements are zero-filled
in feature vectors and separately recorded in a missingness audit.
Class labels may alternatively be joined by nucleus ID from contours.json.
The script does not run nuclear segmentation.

Optional manifest columns: wsi_id, patch_stem, mapping_status.
All mapping_status values must be CONDITIONAL_MATCH. An optional column
embedding_row_index_0based is retained in the audit.
Without a manifest, only discovered ROI directories are audited; absent
directories cannot be detected.

Feature layout: 200 classical Randić indices (5 types × 40 radii),
73 composition and interaction features, and 100 morphology features.
Default radii: 2.5–100 pixels, with a 25-pixel cross-type contact radius.

Outputs: patch_features_373d.csv, feature_names_373d.json,
extraction_audit.csv, morphology_missingness_audit.csv,
unexpected_roi_directories.csv, extraction_config.json.
"""
import argparse
import csv
import json
import re
import time
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

CLASSES = [1, 2, 3, 4, 5]
CLASS_NAMES = {1:'neoplastic',2:'inflammatory',3:'connective',4:'dead',5:'non_neoplastic_epithelial'}
GEOM = ['area_px2','perimeter_px','solidity','eccentricity','extent',
        'circularity','equivalent_diameter','bbox_width','bbox_height','aspect_ratio']
PAIRS = [(a,b) for a in CLASSES for b in CLASSES if a<b]
CLASS_CANDIDATES = ['type','type_id','class','class_id','class_label','nucleus_type','nuclear_type','nuclei_type','cell_type','predicted_type','pred_type_id','pred_type_name','classification','label']
ID_CANDIDATES = ['nucleus_id','nuclei_id','nuclei_uuid','cell_id','instance_id','id','uuid']
ALIASES = {
 'centroid_x_px':['centroid_x_px','centroid_x','x','center_x','cx'],
 'centroid_y_px':['centroid_y_px','centroid_y','y','center_y','cy'],
 'area_px2':['area_px2','area','nuclear_area'],
 'perimeter_px':['perimeter_px','perimeter','nuclear_perimeter'],
 'solidity':['solidity'], 'eccentricity':['eccentricity'],
 'bbox_xmin':['bbox_xmin','bbox_xmin_px','bbox_xmi','bbox_x_min','xmin','bbox_min_x'],
 'bbox_ymin':['bbox_ymin','bbox_ymin_px','bbox_ymi','bbox_y_min','ymin','bbox_min_y'],
 'bbox_xmax':['bbox_xmax','bbox_xmax_px','bbox_xma','bbox_x_max','xmax','bbox_max_x'],
 'bbox_ymax':['bbox_ymax','bbox_ymax_px','bbox_yma','bbox_y_max','ymax','bbox_max_y'],
}

def choose(df, names):
    norm = {str(c).strip().lower():c for c in df.columns}
    return next((norm[n.lower()] for n in names if n.lower() in norm),None)

def normalize_class(x):
    if pd.isna(x): return np.nan
    try:
        v=float(x)
        if v.is_integer() and int(v) in CLASSES:return int(v)
    except (ValueError,TypeError): pass
    t=re.sub(r'[^a-z0-9]','',str(x).lower())
    mapping={'neoplastic':1,'neoplasticepithelial':1,'tumor':1,'tumour':1,'inflammatory':2,'inflammation':2,
             'connective':3,'stromal':3,'dead':4,'necrotic':4,'nonneoplasticepithelial':5,
             'nonneoplastic':5,'epithelial':5}
    return mapping.get(t,np.nan)

def contour_records(obj):
    """Handle common dictionary-of-instances or list-of-instances layouts."""
    if isinstance(obj,dict):
        for key in ['nuclei','nucleus','instances','cells','contours','annotations']:
            if key in obj and isinstance(obj[key],(dict,list)):
                return contour_records(obj[key])
        out=[]
        for k,v in obj.items():
            if isinstance(v,dict):out.append((str(k),v))
        return out
    if isinstance(obj,list):
        return [(str(d.get('nucleus_id',d.get('id',i))),d) for i,d in enumerate(obj) if isinstance(d,dict)]
    return []

def class_from_contours(folder, df):
    p=folder/'contours.json'
    if not p.exists():return None
    obj=json.loads(p.read_text(encoding='utf-8'))
    records=contour_records(obj)
    classes={}
    for k,v in records:
        c=next((v.get(field) for field in CLASS_CANDIDATES if field in v),None)
        if c is not None:
            classes[k]=normalize_class(c)
            for idname in ID_CANDIDATES:
                if idname in v:classes[str(v[idname])]=normalize_class(c)
    idcol=choose(df,ID_CANDIDATES)
    if idcol is None or not classes:return None
    return df[idcol].astype(str).map(classes)

def read_nuclei(folder, class_col=None):
    csvs=sorted(folder.glob('nuclei.csv')) or sorted(folder.glob('nuclei*.csv'))
    if not csvs:raise FileNotFoundError('nuclei.csv not found')
    df=pd.read_csv(csvs[0],low_memory=False)
    if df.empty:raise ValueError('nuclei.csv has no rows')
    xc=choose(df,ALIASES['centroid_x_px']);yc=choose(df,ALIASES['centroid_y_px'])
    if xc is None or yc is None:raise ValueError('Missing centroid_x_px/centroid_y_px')
    cc=choose(df,[class_col] if class_col else CLASS_CANDIDATES)
    if cc is not None:cls=df[cc].map(normalize_class)
    else:cls=class_from_contours(folder,df)
    if cls is None:raise ValueError('No nuclear class column or class-labelled contour IDs; specify --class-col or export nuclear classes')
    out=pd.DataFrame({'x':pd.to_numeric(df[xc],errors='coerce'),
                      'y':pd.to_numeric(df[yc],errors='coerce'), 'type':cls})
    for target,options in ALIASES.items():
        if target.startswith('centroid_'):continue
        col=choose(df,options)
        out[target]=pd.to_numeric(df[col],errors='coerce') if col else np.nan
    invalid=~(np.isfinite(out.x)&np.isfinite(out.y)&out.type.isin(CLASSES))
    dropped=int(invalid.sum());out=out.loc[~invalid].copy().reset_index(drop=True)
    if len(out)==0:raise ValueError('No valid classified nuclei')
    return out,dropped

def geometry(df):
    area=df.area_px2.to_numpy(float);per=df.perimeter_px.to_numpy(float)
    w=(df.bbox_xmax-df.bbox_xmin).to_numpy(float)
    h=(df.bbox_ymax-df.bbox_ymin).to_numpy(float)
    wh=w*h
    def safe_div(a,b):
        z=np.full_like(np.asarray(a,float),np.nan,dtype=float)
        np.divide(a,b,out=z,where=np.isfinite(b)&(b>0))
        return z
    g={'area_px2':area,'perimeter_px':per,
       'solidity':df.solidity.to_numpy(float),
       'eccentricity':df.eccentricity.to_numpy(float),
       'extent':safe_div(area,wh),
       'circularity':safe_div(4*np.pi*area,per**2),
       'equivalent_diameter':2*np.sqrt(np.maximum(area,0)/np.pi),
       'bbox_width':w,'bbox_height':h,
       'aspect_ratio':safe_div(np.maximum(w,h),np.minimum(w,h))}
    return g

def randic_signature(pts,radii):
    """Simple undirected Euclidean radius graph, classical Randić index.
    Recomputed from degrees at each radius; empty/singleton -> zero.
    """
    n=len(pts)
    if n<2:return np.zeros(len(radii))
    tree=cKDTree(pts)
    pairs=tree.query_pairs(r=float(radii[-1]),output_type='ndarray')
    if len(pairs)==0:return np.zeros(len(radii))
    d=np.linalg.norm(pts[pairs[:,0]]-pts[pairs[:,1]],axis=1)
    order=np.argsort(d);pairs=pairs[order];d=d[order]
    out=[]
    for r in radii:
        m=int(np.searchsorted(d,r,side='right'))
        if not m:out.append(0.0);continue
        edges=pairs[:m];deg=np.bincount(edges.ravel(),minlength=n)
        out.append(float(np.sum(1.0/np.sqrt(deg[edges[:,0]]*deg[edges[:,1]]))))
    return np.asarray(out)

def pair_statistics(A,B,radius):
    if len(A)==0 or len(B)==0:return [0.0]*6
    treeB=cKDTree(B);distA,_=treeB.query(A,k=1)
    treeA=cKDTree(A);distB,_=treeA.query(B,k=1)
    nearest=np.r_[distA,distB]
    # pairwise cross-type edge density = number of cross edges / (nA*nB)
    edges=sum(len(x) for x in treeA.query_ball_tree(treeB,radius))
    return [float(np.mean(nearest)),float(np.quantile(nearest,.10)),
            float(edges/(len(A)*len(B))),
            float((np.mean(distA<=radius)+np.mean(distB<=radius))/2),
            float(np.median(nearest)),float(np.quantile(nearest,.90))]

def feature_names(radii):
    names=[]
    for t in CLASSES:
        names.extend([f'randic_{CLASS_NAMES[t]}_r{r:.4f}' for r in radii])
    names += [f'count_{CLASS_NAMES[t]}' for t in CLASSES]
    names += [f'fraction_{CLASS_NAMES[t]}' for t in CLASSES]
    groups=['nearest_mean_px','nearest_p10_px','edge_density','contact_fraction','nearest_median_px','nearest_p90_px']
    for group in groups:
        names.extend([f'{group}_{CLASS_NAMES[a]}__{CLASS_NAMES[b]}' for a,b in PAIRS])
    names+=['total_nuclei','nuclear_type_shannon_entropy','number_of_present_types']
    for t in CLASSES:
        for g in GEOM:
            names.extend([f'{CLASS_NAMES[t]}_{g}_mean',f'{CLASS_NAMES[t]}_{g}_std'])
    assert len(names)==373 and len(set(names))==373
    return names

def extract(df,radii,contact_radius):
    types=df.type.to_numpy(int)
    xy=df[['x','y']].to_numpy(float)
    pts={t:xy[types==t] for t in CLASSES}
    counts=np.array([len(pts[t]) for t in CLASSES],float)
    total=float(len(df))
    fractions=counts/total
    vals=[]
    for t in CLASSES:vals.extend(randic_signature(pts[t],radii))
    vals.extend(counts);vals.extend(fractions)
    pair_vals=[pair_statistics(pts[a],pts[b],contact_radius) for a,b in PAIRS]
    for j in range(6):vals.extend(x[j] for x in pair_vals)
    positive=fractions[fractions>0]
    vals.extend([total,float(-np.sum(positive*np.log(positive))),float(np.sum(counts>0))])
    g=geometry(df)
    for t in CLASSES:
        mask=types==t
        for name in GEOM:
            a=g[name][mask];a=a[np.isfinite(a)]
            vals.extend([float(a.mean()) if len(a) else 0.0,
                         float(a.std(ddof=0)) if len(a) else 0.0])
    v=np.asarray(vals,float)
    assert v.shape==(373,)
    if not np.isfinite(v).all():raise ValueError('Non-finite extracted feature')
    return v

def normalize_patch_stem(name):
    """Strip only a recognized image suffix; do not guess coordinate mappings."""
    p = Path(str(name))
    return p.stem if p.suffix.lower() in ('.png','.jpg','.jpeg','.tif','.tiff') else str(name)


def morphology_diagnostics(df):
    """Independent sidecar flags. The original 373 feature values stay unchanged."""
    geom = geometry(df)
    typ = df.type.to_numpy(int)
    info = {}
    missing_total = 0
    absent_types = 0
    for t in CLASSES:
        mask = typ == t
        n = int(mask.sum())
        if n == 0:
            absent_types += 1
        info[f'n_type_{t}'] = n
        for g in GEOM:
            valid = int(np.isfinite(geom[g][mask]).sum())
            missing = n - valid
            info[f'missing_{CLASS_NAMES[t]}_{g}'] = missing
            missing_total += missing
    info['absent_nuclear_types'] = absent_types
    info['missing_morphology_measurements'] = missing_total
    info['has_missing_morphology'] = int(missing_total > 0)
    return info


def load_expected(mapping_path):
    required = {'wsi_id','patch_stem','mapping_status'}
    mapping = pd.read_csv(mapping_path, dtype=str, keep_default_na=False)
    missing = required - set(mapping.columns)
    if missing:
        raise ValueError(f'Mapping missing columns: {sorted(missing)}')
    bad = mapping[mapping['mapping_status'] != 'CONDITIONAL_MATCH']
    if len(bad):
        raise ValueError(f'Mapping contains {len(bad)} non-CONDITIONAL_MATCH rows; stop.')
    mapping['wsi_id'] = mapping['wsi_id'].str.strip()
    mapping['patch_stem'] = mapping['patch_stem'].str.strip()
    if (mapping['wsi_id'].eq('') | mapping['patch_stem'].eq('')).any():
        raise ValueError('Blank WSI IDs or patch stems in mapping.')
    if mapping[['wsi_id','patch_stem']].duplicated().any():
        raise ValueError('Duplicate (wsi_id, patch_stem) keys in mapping.')
    if 'embedding_row_index_0based' in mapping.columns:
        mapping['embedding_row_index_0based'] = pd.to_numeric(
            mapping['embedding_row_index_0based'], errors='raise').astype(int)
        if mapping[['wsi_id','embedding_row_index_0based']].duplicated().any():
            raise ValueError('Duplicate embedding row indices in mapping.')
    return mapping


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--root', type=Path, required=True,
                        help='Root directory containing exported nuclear tables')
    parser.add_argument('--out', type=Path, required=True,
                        help='Output directory (existing output files will be overwritten)')
    parser.add_argument('--mapping', type=Path, default=None,
                        help='Optional expected-patch manifest CSV')
    parser.add_argument('--class-col', default=None,
                        help='Explicit nuclear class column name, if needed')
    parser.add_argument('--r-min', type=float, default=2.5)
    parser.add_argument('--r-max', type=float, default=100.0)
    parser.add_argument('--contact-radius', type=float, default=25.0)
    parser.add_argument('--strict', action='store_true',
                        help='Stop at the first failed ROI')
    args = parser.parse_args()
    if (not np.isfinite([args.r_min, args.r_max, args.contact_radius]).all()
            or args.r_min <= 0 or args.r_max <= args.r_min or args.contact_radius <= 0):
        parser.error('Invalid radii.')
    if not args.root.is_dir():
        parser.error(f'Segmentation root is not a directory: {args.root}')
    if args.mapping is not None and not args.mapping.is_file():
        parser.error(f'Mapping file does not exist: {args.mapping}')
    args.out.mkdir(parents=True, exist_ok=True)
    radii = np.linspace(args.r_min, args.r_max, 40)
    names = feature_names(radii)
    # Index all ROI directories, including folders that lack nuclei.csv.
    # Expected structure ROIs/<wsi_id>/<patch_stem>/nuclei.csv.
    roi_index = {}
    ambiguous = set()
    n_dirs = 0
    for patient_dir in args.root.iterdir():
        if not patient_dir.is_dir():
            continue
        for roi_dir in patient_dir.iterdir():
            if not roi_dir.is_dir():
                continue
            n_dirs += 1
            key = (patient_dir.name, normalize_patch_stem(roi_dir.name))
            if key in roi_index:
                ambiguous.add(key)
            else:
                roi_index[key] = roi_dir
    print('ROI directories indexed:', n_dirs)
    print('Ambiguous normalized directory keys:', len(ambiguous))

    if args.mapping is not None:
        mapping = load_expected(args.mapping)
        coverage_mode = 'expected_manifest'
    else:
        mapping = pd.DataFrame(
            sorted(roi_index), columns=['wsi_id', 'patch_stem']
        )
        coverage_mode = 'discovered_directories_only'
    n_expected = len(mapping)
    if n_expected == 0:
        parser.error('No ROI directories or expected patches found.')

    print('=' * 88)
    print('373D NUCLEAR DESCRIPTORS | COVERAGE AND MORPHOLOGY AUDIT')
    print('=' * 88)
    print('Segmentation root:', args.root)
    print('Expected patch mapping:', args.mapping)
    print('Coverage mode:', coverage_mode)
    print('Output:', args.out)
    print('Patches to process:', n_expected)
    print('WSIs:', mapping.wsi_id.nunique())
    print('Feature layout: 200 Randić + 73 composition/interactions + 100 morphology')
    print('Missing feature values are zero-filled and separately audited.')
    if args.mapping is not None:
        print('Manifest matches are conditional on historical patch-file identity.')
    else:
        print('No manifest supplied: absent ROI directories cannot be detected.')

    expected_keys = set(zip(mapping.wsi_id, mapping.patch_stem))
    unexpected = sorted(set(roi_index) - expected_keys)
    unexpected_path = args.out/'unexpected_roi_directories.csv'
    with unexpected_path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['patient_id','patch_stem','roi_directory'])
        for key in unexpected:
            w.writerow([*key, str(roi_index[key])])

    features_path = args.out/'patch_features_373d.csv'
    audit_path = args.out/'extraction_audit.csv'
    missing_path = args.out/'morphology_missingness_audit.csv'
    audit_counts = Counter()
    success = 0
    dropped_total = 0
    missing_geom_patches = 0
    t0 = time.time()
    audit_fields = ['patient_id','roi_name','patch_stem','embedding_row_index_0based',
                    'relative_path','status','n_nuclei','dropped_invalid','error']
    missing_fields = ['patient_id','patch_stem','n_nuclei','absent_nuclear_types',
                      'missing_morphology_measurements','has_missing_morphology'] + [
                      f'n_type_{t}' for t in CLASSES] + [
                      f'missing_{CLASS_NAMES[t]}_{g}' for t in CLASSES for g in GEOM]
    feature_fields = ['patient_id','roi_name','relative_path','n_nuclei'] + names

    # Stream rows: avoids retaining a 76,578 x 373 floating-point table in RAM.
    with (features_path.open('w',newline='',encoding='utf-8-sig') as ff,
          audit_path.open('w',newline='',encoding='utf-8-sig') as af,
          missing_path.open('w',newline='',encoding='utf-8-sig') as mf):
        fw = csv.writer(ff)
        aw = csv.DictWriter(af, fieldnames=audit_fields)
        mw = csv.DictWriter(mf, fieldnames=missing_fields)
        fw.writerow(feature_fields)
        aw.writeheader()
        mw.writeheader()
        for i, rec in enumerate(mapping.itertuples(index=False),1):
            slide = str(rec.wsi_id)
            stem = str(rec.patch_stem)
            key = (slide, stem)
            row_index = getattr(rec,'embedding_row_index_0based', '')
            folder = roi_index.get(key)
            relative_path = str(folder.relative_to(args.root)) if folder else ''
            record = dict(patient_id=slide,roi_name=stem,patch_stem=stem,
                          embedding_row_index_0based=row_index,
                          relative_path=relative_path,status='',n_nuclei=0,
                          dropped_invalid=0,error='')
            try:
                if key in ambiguous:
                    raise RuntimeError('AMBIGUOUS_ROI_DIRECTORY: multiple directories share normalized key')
                if folder is None:
                    raise FileNotFoundError('MISSING_ROI_DIRECTORY')
                if not (folder/'nuclei.csv').is_file():
                    raise FileNotFoundError('MISSING_NUCLEI_CSV')
                df, dropped = read_nuclei(folder,args.class_col)
                v = extract(df,radii,args.contact_radius)
                diagnostics = morphology_diagnostics(df)
                fw.writerow([slide,stem,relative_path,len(df)] + [f'{x:.10g}' for x in v])
                mw.writerow(dict(patient_id=slide,patch_stem=stem,n_nuclei=len(df),**diagnostics))
                record.update(status='OK',n_nuclei=len(df),dropped_invalid=dropped)
                success += 1
                dropped_total += dropped
                missing_geom_patches += diagnostics['has_missing_morphology']
            except Exception as e:
                msg = str(e)
                if msg.startswith('MISSING_ROI_DIRECTORY'):
                    status = 'MISSING_ROI_DIRECTORY'
                elif msg.startswith('MISSING_NUCLEI_CSV'):
                    status = 'MISSING_NUCLEI_CSV'
                elif msg.startswith('AMBIGUOUS_ROI_DIRECTORY'):
                    status = 'AMBIGUOUS_ROI_DIRECTORY'
                else:
                    status = 'EXTRACTION_ERROR'
                record.update(status=status,error=f'{type(e).__name__}: {msg}')
                if args.strict:
                    aw.writerow(record)
                    raise
            aw.writerow(record)
            audit_counts[record['status']] += 1
            if i <= 5 or i % 1000 == 0 or i == n_expected:
                print(f'[{i:6d}/{n_expected}] OK={success:6d} '
                      f'failed={i-success:5d} missing-morphology={missing_geom_patches:5d}',flush=True)

    (args.out/'feature_names_373d.json').write_text(json.dumps(names,indent=2),encoding='utf-8')
    config = dict(feature_version='373D_REFERENCE_IMPLEMENTATION_V1',
        historical_equivalence_verified=False,
        coverage_mode=coverage_mode,
        root=str(args.root), mapping=str(args.mapping) if args.mapping is not None else None, output=str(args.out),
        radii_px=radii.tolist(),contact_radius_px=args.contact_radius,
        expected_patches=n_expected,expected_wsi=int(mapping.wsi_id.nunique()),
        indexed_roi_directories=n_dirs,unexpected_roi_directories=len(unexpected),
        successful_patches=success,failed_patches=n_expected-success,
        dropped_invalid_nuclei=dropped_total,
        patches_with_missing_morphology=missing_geom_patches,
        audit_status_counts=dict(audit_counts),
        missingness_policy='Zero-fill absent types and unavailable geometry; separate missingness audit distinguishes these cases.',
        patch_alignment='Exact WSI ID + patch stem; manifest matches, when supplied, are conditional and do not establish historical hash equivalence.')
    (args.out/'extraction_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print('\n'+'='*88)
    print('FINAL EXTRACTION SUMMARY')
    print('='*88)
    print('Expected patches:',n_expected)
    print('Successfully extracted:',success)
    print('Missing/failed:',n_expected-success)
    print('Status counts:',dict(audit_counts))
    print('Unexpected ROI directories:',len(unexpected))
    print('Patches with missing morphology measurements:',missing_geom_patches)
    print('Invalid/unclassified nuclei excluded:',dropped_total)
    print('Feature columns:',len(names))
    print('Runtime seconds:',round(time.time()-t0,1))
    print('Saved:',args.out)
    for name in [features_path.name,audit_path.name,missing_path.name,
                 unexpected_path.name,'feature_names_373d.json','extraction_config.json']:
        print(' ',name)
    if success != n_expected or unexpected or ambiguous:
        print('\nATTENTION: Coverage or directory audit is not clean. Inspect CSVs before joining to attention.')
    else:
        print('\nAll patches in the selected coverage scope have 373D features; inspect morphology missingness before analysis.')
    print('DONE')
    if success == 0:
        raise SystemExit('No valid ROI extracted; inspect extraction_audit.csv.')


if __name__ == '__main__':
    main()
