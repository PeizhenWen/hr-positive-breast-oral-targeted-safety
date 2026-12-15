# Comparative Organ Toxicity Profiles of Seven Oral Targeted Therapies for HR-Positive, HER2-Negative Breast Cancer: An Active-Comparator Pharmacovigilance Study

Analytical scripts, sensitivity analyses, figure-generation routines, and derived summary tables for the study above, using publicly available datasets.

## Contents

### `code/`
- `code/01_download_full_data.py`
- `code/02_analyze.py`
- `code/04_make_figures.py`
- `code/tnr_nogrid_mpl.py`

### `results/`
- `results/master_results.json`
- `results/raw_data_sha256.json`

### `environment/`
- `environment/raw_data_sha256.json`
- `environment/python_requirements.lock`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python and/or R dependencies listed in `environment/`.
2. Retrieve the public source datasets using the acquisition scripts in `code/`.
3. Execute the analytical and statistical scripts in `code/` to regenerate `results/master_results.json` and derived summary tables.
4. Run the figure-generation script(s) in `code/` to reproduce the publication figures in `figures/`.
