# Beyond Prediction: Mathematical Insights into Pathology Foundation Models

**Hammam M. AlGhamdi and Zeeshan Shahid**

This repository accompanies a study of mathematical nuclear descriptors
for tissue characterization and the functional assessment of pathology
foundation models (FMs). The supplied scripts are intended to make the
implemented methods and selected experimental procedures inspectable.
They are not a self-contained reproduction of every reported result.

## Mathematical nuclear descriptors

| Feature group | Dimensions |
|---|---:|
| Multiscale classical Randić index | 200 |
| Nuclear composition | 13 |
| Cross-type nuclear interactions | 60 |
| Nuclear morphology | 100 |
| Total | 373 |

Five nuclear types are considered: neoplastic, inflammatory, connective,
dead, and non-neoplastic epithelial. Proximity graphs use 40 radii from
2.5 to 100 pixels. Cross-type interaction measurements use a 25-pixel
contact radius.

## Repository contents

| File | Scope |
|---|---|
| `extract_features_373d.py` | Reference implementation of the 373D descriptors from exported nuclear tables (already available in this repository). |
| `verify_randic_formulation.py` | Streaming checks of classical Randić bounds and feature dimensionality. Bounds alone do not identify the extraction formula. |
| `BCNB/patch_level_fusion.py` | UNI (1,024D) + nuclear descriptors (373D), exact patch matching, fixed five-fold MIL training and evaluation. |
| `BCNB/frozen_UNI2_assessment.py` | Frozen UNI2-h attention contrasts, patch removal, multiscale Randić contrasts, statistical analysis and cellularity restriction. |
| `BCNB/matched_morphology_removal.py` | Matched circularity/extent patch removal for frozen UNI2-h and Virchow, including random removal, bootstrap intervals and Holm correction. |
| `LungHist700/foundation_model_extraction.py` | Frozen original UNI2-h and Virchow embeddings, four-tile pooling and alignment to a supplied mathematical cohort. |
| `LungHist700/nnMIL_5fold.py` | Four FM-only/fusion configurations, patient-grouped five-fold evaluation with image-level MIL bags. |

The assessment scripts retain the original model-specific experimental
parameters and use saved held-out models and existing aligned bags.
They do not use the nuclear descriptors as inputs to the frozen FM-only
classifiers during the attention and removal analyses.

## Installation

Python 3.11 or later is recommended for the pinned core dependencies.
For descriptor extraction alone:

```bash
python -m pip install numpy==2.3.5 pandas==2.2.3 scipy==1.17.0
```

For the additional scripts:

```bash
python -m pip install -r requirements.txt
```

The pinned core versions were used to test the standalone descriptor
implementation. Other dependency versions are not pinned because the exact
historical environment was not supplied. Use a compatible PyTorch,
torchvision, CUDA and nnMIL environment for experiments. Install the
original compatible nnMIL checkout separately under the data root described
below. The BCNB fusion script checks for the feature-only HDF5 loader and
Windows worker adjustments in that installation. Those modified nnMIL source
files and historical version/commit are not included here. Do not assume
that an arbitrary current nnMIL checkout is interchangeable.

Use only trusted checkpoint files: the supplied loading procedures may
deserialize PyTorch files. Obtain the original FM checkpoints separately
and follow their access conditions. Never commit access tokens.

## Feature extraction and mathematical audit

Required structure for the standalone reference extractor:

```text
ROIs/
  <wsi_id>/
    <patch_stem>/
      nuclei.csv
      contours.json   (optional)
```

Nuclear tables require centroid coordinates and nuclear types. Morphology
measurements are used where available; unavailable feature values are
zero-filled and audited separately. Nuclear labels may also be joined from
the optional contours file by nucleus ID. The reference script does not
perform HoVer-Net inference.

```bash
python extract_features_373d.py --root ROIs --out features
python verify_randic_formulation.py --csv features/patch_features_373d.csv
```

An optional expected-patch manifest can be supplied to the extractor via
`--mapping mapping.csv` (columns: `wsi_id`, `patch_stem`, and
`mapping_status` with values `CONDITIONAL_MATCH`; optional
`embedding_row_index_0based`). Only manifest mode can detect expected
patch directories that are absent. Without a manifest, coverage refers
only to discovered ROI directories.

Output files include `patch_features_373d.csv`, `feature_names_373d.json`,
`extraction_audit.csv`, `morphology_missingness_audit.csv`,
`unexpected_roi_directories.csv`, and `extraction_config.json`.

## Configure paths for experimental scripts

The portable copies preserve the original relative input hierarchy but
replace personal workstation paths with a configurable root. Set
`BEYOND_PREDICTION_DATA_ROOT` to an absolute directory containing your
existing experiment files. If unset, the current working directory is used.
Run the scripts from the repository root.

Linux/macOS:

```bash
export BEYOND_PREDICTION_DATA_ROOT="/path/to/experiment-data"
```

Windows PowerShell:

```powershell
$env:BEYOND_PREDICTION_DATA_ROOT = "D:\experiment-data"
```

Expected paths (relative to the configured root):

```text
nnMIL/                              # compatible checkout
nnMIL_results/                      # original checkpoints and test predictions
RGB_UNI/
  BCNB_256_UNI_features/             # .pt files with features and patch_ids
  BCNB_fixed_patient_5fold/
    wsi_fold_assignments.csv
  BCNB_nnMIL_UNI_373D/
    nnMIL_fixed_outer5_tasks/       # original UNI fold dataset CSV/JSON
    nnMIL_UNI2_1536_Nuclear373_5fold/
    nnMIL_Virchow2560_Nuclear373_5fold/
seg_bcnb_paper_patches/
  BCNB_373D_Features_Final/
    patch_features_373d.csv
LungHist700/
  dataset/all_patches/
  Beyond_Prediction/
    Mathematical/
      patch_metadata.csv
      math_373D.npy
      feature_names.json
    Foundation_Models/              # aligned output from FM extraction
seg_LungHist700_NEW/
  ROIs/                             # corresponding .dat segmentation files
```

This layout is illustrative: the original trained task folders, checkpoints,
saved prediction files, alignment audits and feature bags must also be
present, with the filenames checked by each script. Original task plans
that contain absolute paths may need to be relinked to the local data root
before running. Preserve the actual patient grouping and saved fold
assignments; do not generate new BCNB folds as a substitute.

### BCNB

The patch fusion code consumes 1,024D UNI embeddings with explicit patch
identifiers and 373D descriptors. It requires the original UNI-only fold
task definitions and expects 1,058 patients, including 277 HER2-positive
patients, 76,578 original UNI patches and 76,409 matched patches. The
assessment scripts require the original matched FM-only and fused bags,
the held-out fold tasks, trained FM-only checkpoints and saved predictions.
The matched-removal script also needs the saved nuclear column ordering
in each model's `alignment_audit.json`.

```bash
python BCNB/patch_level_fusion.py
python BCNB/frozen_UNI2_assessment.py
python BCNB/matched_morphology_removal.py
```

The fusion script may train models if compatible completed outputs are not
present. The frozen assessment scripts reproduce the existing probabilities
before performing removal analyses and do not retrain models. Their
generated outputs are not included. Run against a working copy of the
experiment directories to protect prior artifacts.

### LungHist700

The FM extraction script requires the original LungHist700 mathematical
manifest and matrices (not generated by the supplied BCNB reference
extractor), original patch images, and corresponding segmentations. The
manifest includes patch identifiers, patient/image metadata and source-file
size/modification-time fingerprints used in alignment checks. The
LungHist700-specific segmentation export/manifest construction script is
not included. Official model weights are resolved from their original
repositories or optional local directories:
`BP_UNI2_CHECKPOINT_DIR` and `BP_VIRCHOW_CHECKPOINT_DIR`.

```bash
python LungHist700/foundation_model_extraction.py
python LungHist700/nnMIL_5fold.py
```

The second script expects the first script's `Foundation_Models/Aligned`
outputs. It prepares image bags, uses patient-grouped folds and may train
models. Matching the historical partitions requires the same eligible
image/patient manifest and split configuration. These scripts do not
contain the final LungHist700 attention/removal and normalized graph
assessment.

## Datasets and models

- BCNB: https://bcnb.grand-challenge.org/
- LungHist700: https://doi.org/10.6084/m9.figshare.25459174
- UNI2-h model repository: https://huggingface.co/MahmoodLab/UNI2-h
- Virchow model repository: https://huggingface.co/paige-ai/Virchow

Access is subject to the original providers' terms. Raw images,
patient-level records, embeddings, model weights and trained checkpoints
are not distributed in this repository.

## Reproducibility and scope

The feature extraction script implements the documented descriptor
definitions. Numerical equivalence to the historical cached features used
in the reported experiments has not been established. The mathematical
bounds audit is not an equivalence test.

The additional research scripts are portable copies of the supplied
UNI patch-fusion, UNI2-h assessment, matched morphology-removal,
LungHist700 FM extraction and nnMIL training implementations. Computational
procedures were retained; path configuration and documentation were
adjusted. The supplied UNI2-h assessment averages the saved nuclear
features (including any zero-filled values). It should not be treated as
evidence that the final manuscript's eligibility treatment of undefined
morphology/distance values has been independently reproduced.

The full six-model BCNB assessment, other BCNB model training/fusion
scripts, LungHist700-specific mathematical extraction, and the final
LungHist700 graph and perturbation analysis scripts are not included.
Neither the original saved fold files nor the exact nnMIL source
modifications are supplied. The repository therefore provides selected
experimental code, not a complete reproducibility package.

Syntax checks and selected synthetic tests were performed on the portable
copies. Model training and clinical-data analysis were not rerun.
See `VALIDATION.md` for the checks performed.

## Contact

Zeeshan Shahid  
Department of Mathematics, COMSATS University Islamabad, Pakistan  
Email: zeeshanshahid9515@gmail.com
