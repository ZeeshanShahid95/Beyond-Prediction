#!/usr/bin/env python3
"""Audit the bounds and dimensionality of cached classical Randić features.

This is a bounds check, not a proof of the original extraction formula.
Usage: python verify_randic_formulation.py --csv /path/to/patch_features_373d.csv
Optional: --config /path/to/extraction_config.json
"""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    CSV = args.csv
    ROOT = CSV.parent
    assert CSV.exists(), f'Missing file: {CSV}'
    config = args.config or ROOT / 'extraction_config.json'
    if config.exists():
        print('\nEXTRACTION CONFIGURATION')
        print(json.dumps(json.loads(config.read_text(encoding='utf-8-sig')), indent=2))
    else:
        print('\nExtraction configuration not found.')

    columns = pd.read_csv(CSV, nrows=0).columns.tolist()
    types = ['neoplastic', 'inflammatory', 'connective', 'dead', 'non_neoplastic_epithelial']
    randic_cols = [c for c in columns if c.startswith('randic_')]
    print('\nTotal CSV columns:', len(columns))
    print('Total Randic features:', len(randic_cols))
    assert len(randic_cols) == 200, 'Expected 200 Randic features'
    results = {t: dict(min=np.inf, max=-np.inf, above_one=0, below_zero=0,
                       above_n_over_2=0, nonfinite=0, total_values=0) for t in types}
    count_cols = [f'count_{t}' for t in types]
    assert all(c in columns for c in count_cols), 'Missing nuclear count columns'
    n_patches = 0
    tol = 1e-5

    # Read only the relevant columns, in manageable chunks.
    for df in pd.read_csv(CSV, usecols=randic_cols + count_cols, chunksize=5000):
        n_patches += len(df)
        for t in types:
            cols = [c for c in randic_cols if c.startswith(f'randic_{t}_r')]
            assert len(cols) == 40, f'Expected 40 radii for {t}'
            R = df[cols].to_numpy(dtype=float)
            n = df[f'count_{t}'].to_numpy(dtype=float)
            finite = np.isfinite(R)
            valid = finite & np.isfinite(n[:, None])
            s = results[t]
            if finite.any():
                s['min'] = min(s['min'], R[finite].min())
                s['max'] = max(s['max'], R[finite].max())
            s['above_one'] += int(np.sum(finite & (R > 1 + tol)))
            s['below_zero'] += int(np.sum(finite & (R < -tol)))
            s['above_n_over_2'] += int(np.sum(valid & (R > n[:, None] / 2 + tol)))
            s['nonfinite'] += int(np.sum(~valid))
            s['total_values'] += R.size

    assert n_patches > 0, 'Feature table is empty'
    summary = pd.DataFrame(results).T
    print('\nPATCHES CHECKED:', n_patches)
    print('\nRANDIC MATHEMATICAL AUDIT')
    print(summary.to_string())
    print('\nFINAL INTERPRETATION')
    if summary['nonfinite'].sum() > 0:
        print('WARNING: Nonfinite values detected.')
    if (summary['above_one'].sum() > 0 and summary['above_n_over_2'].sum() == 0
            and summary['below_zero'].sum() == 0 and summary['nonfinite'].sum() == 0):
        print('Values are inconsistent with normalized Randic.')
        print('Values satisfy the classical Randic bounds.')
    elif (summary['above_one'].sum() == 0 and summary['below_zero'].sum() == 0
          and summary['above_n_over_2'].sum() == 0 and summary['nonfinite'].sum() == 0):
        print('Values are compatible with normalized Randic.')
        print('However, normalization is not proven.')
    else:
        print('Unexpected values. Inspect feature construction.')
    print('Bounds alone cannot establish the exact extraction formula.')
    print('\nNo source files modified. No experiments performed.')


if __name__ == "__main__":
    main()
