# Beyond Prediction: Mathematical Insights into Pathology Foundation Models

**Authors:** Hammam M. AlGhamdi and Zeeshan Shahid

## Overview

This repository accompanies our manuscript investigating mathematical
nuclear descriptors for tissue characterization and the functional
assessment of pathology foundation models.

The supplied Python script provides a reference implementation of the
373-dimensional nuclear representation computed independently of
foundation model embeddings.

## Mathematical Nuclear Descriptors

| Feature group | Dimensions |
|---|---:|
| Multiscale Randić indices | 200 |
| Nuclear composition | 13 |
| Cross-type nuclear interactions | 60 |
| Nuclear morphology | 100 |
| Total | 373 |

The framework considers five nuclear types:

- Neoplastic
- Inflammatory
- Connective
- Dead
- Non-neoplastic epithelial

Classical Randić indices are computed using Euclidean proximity graphs
at 40 radii ranging from 2.5 to 100 pixels. Cross-type nuclear
interactions use a contact radius of 25 pixels.

## Installation

Python 3.10 or later is recommended.

```bash
pip install numpy pandas scipy
```

## Input Data

The script expects exported nuclear segmentation results organized as:

```text
ROIs/
    patient_id/
        patch_id/
            nuclei.csv
            contours.json
```

Nuclear centroid coordinates and nuclear type labels are required.
Morphological measurements are used when available.

The contours.json file is optional if nuclear class labels are already
available in nuclei.csv.

## Feature Extraction

```bash
python extract_features_373d.py --root ROIs --out features
```

An optional expected-patch mapping can be supplied to audit extraction
coverage:

```bash
python extract_features_373d.py --root ROIs --out features --mapping mapping.csv
```

## Output Files

- patch_features_373d.csv
- feature_names_373d.json
- extraction_audit.csv
- morphology_missingness_audit.csv
- unexpected_roi_directories.csv
- extraction_config.json

## Datasets

- BCNB: https://bcnb.grand-challenge.org/
- LungHist700: https://doi.org/10.6084/m9.figshare.25459174

Data access is subject to the terms specified by the original
dataset providers.

## Reproducibility Note

The supplied script implements the documented mathematical descriptor
definitions. Numerical equivalence to the historical cached features
used in the reported experiments has not been established.

This repository currently provides feature extraction code rather
than the complete experimental and model-assessment pipeline.

## Contact

Zeeshan Shahid

Department of Mathematics,
COMSATS University Islamabad, Pakistan

Email: zeeshanshahid9515@gmail.com
