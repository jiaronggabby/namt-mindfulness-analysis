# NAMT mindfulness analysis

This repository contains the analysis code for an exploratory secondary analysis of the A-MindREaL/NAMT study. The participant-level workbook is private and is not included in the repository.

## Install

```bash
pip install -r requirements.txt
```

## Inputs

Place the authorized workbook at:

```text
data/NAMT_submission_workbook.xlsx
```

The workbook must contain the case outcome sheets and the `Diff100_*` and `Diff500_*` sheets. When local corrected-data CSV files are available, they are used; otherwise the diffusion sheets in the workbook provide the fallback source.

## Run

```bash
python run_namt_analysis.py
```

The script writes tables, audit files, and figures to `output/`.

The primary analysis is a fixed-size, case-specific profiling procedure. The Elastic Net penalty is selected to obtain a profile close to 20 nonzero coefficients; this is not a cross-validated claim of an optimal predictive model. The four cases are descriptive, and the pooled `M2G23` case represents an adversity-related no-feedback context. It is not a comparison of active and sham feedback conditions.

Outcome values are checked against the stored case sheets using `record_id` when available. For legacy sheets without an ID, the script requires a unique, well-supported match on shared participant fields and writes `output/outcome_source_audit.csv`. It stops when the match is missing or ambiguous instead of silently relying on row order.

The diffusion component is a supplementary marginal outcome-fidelity diagnostic. It does not add synthetic observations to the participant-level analysis and does not establish multivariable fidelity or downstream predictive utility.

