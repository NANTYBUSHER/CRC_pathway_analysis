# Pathway mutation burden in colorectal cancer – code repository

This repository contains the code used for the analysis in the manuscript:

**Pathway-level mutation burden and its association with clinicopathological features in colorectal cancer**

## Requirements

Install required packages with: `pip install -r requirements.txt`

## Data

The analysis requires an Excel file `data/data.xlsx` containing patient clinical and mutation data. The file structure is described in `data/README.md` (provided). Due to patient privacy restrictions, the original data cannot be shared.

## Running the analysis

Execute the main script in order:

`clinic_analysis.py` `single_cell_analysis.py` `figures_and_tables_generate.py`

Outputs:

- `figures/` – main figures (conclusion1, 3, 4, 5, risk_model_roc, threshold_analysis, conclusion2_fdr, Figure1_MIF_macrophage_phenotypes.png, Figure2_patient_MIF_MET.png,Figure3_receptor_expression.png, Figure4_ligand_comparison)
- `supp_figures/` – supplementary figures (supp_fig1–2)
- `tables/` – all tables in Excel format
