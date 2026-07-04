# Interpretable Neuropsychiatric Diagnosis via Concept-Guided Graph Neural Networks

Research code for **Interpretable Neuropsychiatric Diagnosis via Concept-Guided Graph Neural Networks** on rs-fMRI data, applied to disorder-vs-healthy classification
(OCD / Anxiety vs Healthy). The pipeline builds per-subject FC graphs from
the Glasser 379-region parcellation, optionally runs contrastive
pretraining, then trains a lightweight GCN classifier and computes
concept–region similarity scores for interpretability.



---

## Repository structure

```
Concept_Medical_repo/
├── README.md                       # this file
├── LICENSE                         # MIT (code only; data terms differ)
├── .gitignore
├── requirements.txt
│
├── FC_Graph_visualization.py       # ★ main entry — build FC graphs, train GCN
├── FC_run1.py                      # alt pipeline for the `fc_run1` cohort
├── calculate_similarity_score.py   # concept-region similarity + analysis
├── concept_generate.py             # LLM-driven concept / feature curation
├── data_process.py                 # data preprocessing (CBCL, run1 lists)
├── plot.py                         # publication figures from saved artifacts
├── process_nii.py                  # tiny NIfTI slice-viewer helper
├── clip.py                         # zero-shot CLIP example (Replicate API)
│
├── features.json                   # (legacy) initial concept set
├── features_final.json             # main concept set used in experiments
├── features_final_gpt4.1.json      # GPT-4.1 refined concept set
├── features_single_region.json     # per-region concept variants
│
├── tutorial.ipynb                  # walkthrough / EDA notebook
│
└── data/                           # ← put data files here (git-ignored)
    └── README.md                   # exact files & how to obtain them
```

Everything under `data/`, all `model_epoch_*.pt` checkpoints, generated
plots, and the ABCD-derived label CSVs are **excluded from the git
repository** via `.gitignore`. See [`data/README.md`](data/README.md) for
the list of data files you need to provide locally.

## Description of the main modules

| File                              | Role                                                                                                   |
| --------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `FC_Graph_visualization.py`       | Main entry point. Loads FC tensors, builds per-subject PyG graphs, optional contrastive pretraining, trains a 2-layer GCN, saves checkpoints, plots curves. |
| `FC_run1.py`                      | Earlier / alternative training loop targeting the `fc_run1` cohort variants (ADHD/CD/ODD).             |
| `calculate_similarity_score.py`   | Loads a trained checkpoint and computes concept-region cosine-similarity matrices and metadata.        |
| `concept_generate.py`             | Prompts / merges LLM outputs into the concept dictionaries in `features_*.json`.                       |
| `data_process.py`                 | Aligns CBCL labels with subjects in `fc_run1_list.pkl`, produces the joined label pickles.             |
| `plot.py`                         | Reproduces the ablation and concept-similarity figures from saved `.npy` / `.pkl` artifacts.           |
| `process_nii.py`                  | Small helper that saves axial slices of a NIfTI volume as PNGs.                                        |
| `clip.py`                         | Standalone zero-shot CLIP example via the Replicate API (requires `REPLICATE_API_TOKEN`).              |

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# torch-geometric wheels depend on your torch + CUDA build.
# Follow: https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html
```

Tested with Python 3.9, PyTorch ≥ 1.12, PyTorch Geometric ≥ 2.1.

## Data

The rs-fMRI and label files are **not** shipped with this repository because
the ABCD Study is under a restricted data-use agreement.

1. Obtain the required files (see [`data/README.md`](data/README.md)).
2. Place FC pickles under `./data/` and the label CSVs at the repository
   root.
3. Verify the layout matches the paths referenced by the scripts (e.g.
   `./data/FC_data.pkl`, `./baseline_ocd_anx_labels.csv`,
   `./abcd_diagnosis_sum_baseline_n11976.csv`).

If you only have the original R file
(`rsFC_03mm_glasser_379x379xn7844.RData`), a helper inside
`FC_Graph_visualization.py` can regenerate `FC_data.pkl` via `rpy2`.

## Quick start

```bash
python FC_Graph_visualization.py
```

By default this trains an OCD-vs-Healthy classifier for `num_epochs = 5000`
and periodically writes `model_epoch_*.pt`. For a fast sanity check, edit
the epoch count near the top of the training loop (e.g. 50–200).

To switch the positive class to Anxiety, change the line:

```python
positive_indices = ocd_indices          # → anx_indices_153
```

## Configuration knobs

The main script exposes three small config dicts near the top:

```python
FEATURES_CFG = {
    'clustering': False,
    'betweenness': False,
    'eigenvector': False,
    'pagerank': False,
    'avg_neighbor_degree': True,
    'identity_onehot': True,
}

TRAIN_CFG = {
    'dropedge_p': 0.2,
    'dropout_p': 0.5,
    'label_smoothing': 0.1,
    'patience': 20,
    'eval_every': 1,
}

PRETRAIN_CFG = {
    'enable': True,
    'epochs': 1,
    'batch_size': 64,
    'temperature': 0.2,
    'edge_drop_p': 0.2,
    'feat_mask_p': 0.1,
}
```

## Reproducing figures

After training, run:

```bash
python calculate_similarity_score.py   # writes *_concept_similarity_matrix_gcn.npy / _meta_gcn.pkl
python plot.py                         # reads those artifacts and writes PNG/PDF figures
```

## Secrets

`clip.py` uses the [Replicate](https://replicate.com/) API and reads the
token from the environment variable `REPLICATE_API_TOKEN`. Never commit an
API key to the repository — the `.gitignore` covers `.env` files.

## Citation

```bibtex
@article{wang2025interpretable,
  title={Interpretable Neuropsychiatric Diagnosis via Concept-Guided Graph Neural Networks},
  author={Wang, Song and Lei, Zhenyu and Tan, Zhen and Li, Jundong and Rasero, Javier and Zhang, Aiying and Agarwal, Chirag},
  journal={arXiv preprint arXiv:2510.03351},
  year={2025}
}
```

## License

Code is released under the [MIT license](LICENSE). The rs-fMRI data,
derived labels, and any downstream artifacts remain subject to the ABCD
Study's data-use agreement and are not covered by this license.
