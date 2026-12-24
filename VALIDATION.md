# Validation of the repository update

This document records checks on the portable source copies, not on the
historical clinical experiment outputs.

| Check | Result |
|---|---|
| Python syntax (all six new scripts) | Passed |
| AST comparison of all top-level function definitions with the five supplied experiment scripts | Identical |
| Synthetic morphology matching, including an ineligible case | Passed |
| Synthetic LungHist700 grouped five-fold partition (class coverage, mutually disjoint train/validation/test patients, unique complete test image coverage) | Passed |
| Synthetic classical Randić bounds audit (200 values; R=1.5 with three nuclei) | Passed |

Changes to the experiment scripts are confined to configurable data-root
paths, optional local FM checkpoint directories, and documentation. The
Randić audit is wrapped in a CLI to accept a feature CSV path. No reported
scientific results were changed or regenerated. The original feature
extraction script already present in the repository is not replaced by
this update.

The syntax and synthetic tests did not require clinical data, trained
checkpoints or GPU execution. The local validation environment did not
contain PyTorch, h5py, timm or nnMIL, so no full inference, training,
embedding extraction or HDF5 workflow was executed. Historical feature
equivalence and exact reproduction of reported metrics have not been
established. See the repository README for missing inputs, code scope,
and limitations.
