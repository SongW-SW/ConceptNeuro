# Data directory

Data files are **not** included in this repository because the underlying
resting-state fMRI cohort (ABCD Study) is under a restricted data-use
agreement. To run the code you need to obtain the data yourself and place
the files listed below into this directory (`./data/`) and the repository
root, respectively.

## Expected files

Under `./data/`:

| File                | Description                                                                 |
| ------------------- | --------------------------------------------------------------------------- |
| `FC_data.pkl`       | Pre-extracted rs-fMRI functional-connectivity tensor + metadata (main).     |
| `FC_run1_data.pkl`  | FC tensor for the `run1` variant (used by `FC_run1.py`).                    |
| `fc_run1_list.pkl`  | Subject-ordered list of FC matrices for run1 experiments.                   |
| `fc_run1_label.csv` | Labels aligned to `fc_run1_list.pkl`.                                       |
| `cbcl01.txt`        | CBCL raw tab-separated table (used by `data_process.py`).                   |
| `fc_run1.RData`     | Optional: original R data file — needed only for regeneration via `rpy2`.   |

Under the **repository root** (see main `README.md`):

| File                                       | Description                            |
| ------------------------------------------ | -------------------------------------- |
| `abcd_diagnosis_sum_baseline_n11976.csv`   | ABCD diagnosis summary labels.         |
| `baseline_ocd_anx_labels.csv`              | OCD / anxiety baseline labels.         |

## Regenerating `FC_data.pkl` from `fc_run1.RData`

If you have the original R file, the helper inside
`FC_Graph_visualization.py` can regenerate the pickle. It requires an R
installation and `rpy2`:

```bash
pip install rpy2
python FC_Graph_visualization.py  # will call the regeneration helper if pkl is missing
```
