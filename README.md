# ConceptNeuro

# ICLR 2026 Submission: Concept_Medical

This repository is provided for ICLR 2026 submission review and reproducibility.

## Quick start

1) Environment

```bash
python -m venv .venv && source .venv/bin/activate  # or use conda
pip install --upgrade pip
pip install numpy pandas matplotlib networkx scikit-learn tqdm torch
# Torch Geometric needs to match your Torch/CUDA. Please follow:
# https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html
pip install torch-geometric

# Optional (only if you plan to regenerate data from RData)
pip install rpy2
```

2) Data

- Place the following files under `./data/`:
  - `FC_data.pkl` (pre-extracted rs-fMRI FC tensor and metadata). If you have the original RData file (`rsFC_03mm_glasser_379x379xn7844.RData`), you can generate `FC_data.pkl` using the helper function inside `FC_Graph_visualization.py` (requires R + rpy2).
- Keep the label CSVs in the repository root as provided:
  - `abcd_diagnosis_sum_baseline_n11976.csv`
  - `baseline_ocd_anx_labels.csv`

3) Run

```bash
python train.py
```

This will:
- Build per-subject graphs from `data/FC_data.pkl`
- Construct a binary classification dataset (default: OCD vs Healthy)
- Optionally run a short contrastive pretraining
- Train a 2-layer GCN classifier and periodically save checkpoints: `model_epoch_*.pt`
- Plot training curves and save figures

Tip: To switch the positive class to Anxiety instead of OCD, edit the line:

```python
positive_indices = ocd_indices  # change to anx_indices_153 for Anxiety vs Healthy
```


## Configuration knobs (in train.py)

Feature computation and training are controlled via three small dictionaries:

```python
FEATURES_CFG = {
    'clustering': False,
    'betweenness': False,
    'eigenvector': False,
    'pagerank': False,
    'avg_neighbor_degree': True,
    'identity_onehot': True
}

TRAIN_CFG = {
    'dropedge_p': 0.2,
    'dropout_p': 0.5,
    'label_smoothing': 0.1,
    'patience': 20,
    'eval_every': 1
}

PRETRAIN_CFG = {
    'enable': True,
    'epochs': 1,
    'batch_size': 64,
    'temperature': 0.2,
    'edge_drop_p': 0.2,
    'feat_mask_p': 0.1
}
```

Adjust these to trade off speed vs. accuracy and to enable/disable specific graph features.


## Notes on data regeneration (optional)

If you have the original RData (`rsFC_03mm_glasser_379x379xn7844.RData`), you can regenerate `data/FC_data.pkl` using the helper in `FC_Graph_visualization.py` (requires a working R installation and `rpy2`).


## License and usage

This repository is provided for academic review and reproduction. Please use responsibly and in accordance with dataset licenses and applicable IRB/ethics approvals.


