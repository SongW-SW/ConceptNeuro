import pickle as pkl
import random
import sys

import numpy as np
from numpy.ma.core import indices

import matplotlib.pyplot as plt
import networkx as nx
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from tqdm import tqdm

# disable warnings
import warnings

warnings.filterwarnings("ignore")


def draw_figre():
    # If `data` is a list of arrays
    sample = data['rsFC_array_n7844'][:, :, 0]  # Choose one sample
    threshold = 0.6
    adj_matrix = (np.abs(sample) > threshold) * sample

    # Create graph
    G = nx.from_numpy_array(adj_matrix)
    pos = nx.spring_layout(G, seed=42)

    plt.figure(figsize=(10, 10))

    # remove self-loops
    G.remove_edges_from(nx.selfloop_edges(G))

    nx.draw_networkx_nodes(G, pos, node_size=20)
    nx.draw_networkx_edges(G, pos, alpha=0.4)
    plt.title("Functional Connectivity Graph (Threshold > 0.6)")
    plt.axis('off')

    # sve
    plt.savefig("functional_connectivity_graph.png", dpi=300)
    plt.show()


def load_r_data(file_path):
    import rpy2.robjects as robjects
    from rpy2.robjects import r, globalenv

    robjects.r['load']('./data/rsFC_03mm_glasser_379x379xn7844.RData')

    # List all loaded variable names
    var_names = robjects.r['ls']()
    print("Loaded variables:", var_names)

    total_data = dict()
    for name in var_names:
        print(f"Variable: {name}, Type: {type(globalenv[name])}")
        py_obj = np.array(globalenv[name])
        total_data[name] = py_obj

        print(py_obj.shape)

    # save it
    with open('./data/FC_data.pkl', 'wb') as f:
        pkl.dump(total_data, f)


data = pkl.load(open('./data/FC_data.pkl', 'rb'))

print(data.keys())
print(data['subject_list_n7844_ge600s'])
print(data['rsFC_array_n7844'].shape)

subject_7k_names = set(data['subject_list_n7844_ge600s'])

print(len(subject_7k_names))

# read in a csv file
import pandas as pd

subject_file = pd.read_csv('./baseline_ocd_anx_labels.csv')

# extract the values of column 'subjectkey' into a list for rows with column 'Anx_sub' equal to 'Anx'
anx_subjects = subject_file[subject_file['Anx_sub'] == 'Anx']['subjectkey'].tolist()

# for each element in anx_subjects, remove '_'
anx_subjects = [subject.replace('_', '') for subject in anx_subjects]

# extract the indices of the subjects in the data['subject_list_n7844_ge600s'] that are in anx_subjects
anx_indices_153 = [i for i, subject in enumerate(data['subject_list_n7844_ge600s']) if subject in anx_subjects]

print('1807 file', len(anx_indices_153))

# extract the values of column 'subjectkey' into a list for rows with column 'OCD' equal to '1'
ocd_subjects = subject_file[subject_file['OCD'] == 1]['subjectkey'].tolist()

# for each element in ocd_subjects, remove '_'
ocd_subjects = [subject.replace('_', '') for subject in ocd_subjects]

# extract the indices of the subjects in the data['subject_list_n7844_ge600s'] that are in ocd_subjects
ocd_indices = [i for i, subject in enumerate(data['subject_list_n7844_ge600s']) if subject in ocd_subjects]

# print(subject_file.keys())
# print(anx_subjects[:20])
print(len(ocd_indices))

subject_file_10k = pd.read_csv('./abcd_diagnosis_sum_baseline_n11976.csv')

anx_subjects = subject_file_10k[subject_file_10k['Anx'] == 1]['subjectkey'].tolist()

# for each element in anx_subjects, remove '_'
anx_subjects = [subject.replace('_', '') for subject in anx_subjects]

# extract the indices of the subjects in the data['subject_list_n7844_ge600s'] that are in anx_subjects
anx_indices = [i for i, subject in enumerate(subject_7k_names) if subject in anx_subjects]

print('anxiety', len(anx_indices))

ocd_subjects = subject_file_10k[subject_file_10k['OCD'] == 1]['subjectkey'].tolist()
# for each element in ocd_subjects, remove '_'
ocd_subjects = [subject.replace('_', '') for subject in ocd_subjects]
# extract the indices of the subjects in the data['subject_list_n7844_ge600s'] that are in ocd_subjects
ocd_indices = [i for i, subject in enumerate(subject_7k_names) if subject in ocd_subjects]
print('ocd num', len(ocd_indices))

ADHA_subjects = subject_file_10k[subject_file_10k['ADHD'] == 1]['subjectkey'].tolist()
ADHA_subjects = [subject.replace('_', '') for subject in ADHA_subjects]
ADHA_indices = [i for i, subject in enumerate(subject_7k_names) if subject in ADHA_subjects]
print('ADHA num', len(ADHA_indices))

ODD_subjects = subject_file_10k[subject_file_10k['ODD'] == 1]['subjectkey'].tolist()
ODD_subjects = [subject.replace('_', '') for subject in ODD_subjects]
ODD_indices = [i for i, subject in enumerate(subject_7k_names) if subject in ODD_subjects]
print('ODD num', len(ODD_indices))

Cond_subjects = subject_file_10k[subject_file_10k['Cond'] == 1]['subjectkey'].tolist()
Cond_subjects = [subject.replace('_', '') for subject in Cond_subjects]
Cond_indices = [i for i, subject in enumerate(subject_7k_names) if subject in Cond_subjects]
print('Cond num', len(Cond_indices))

healthy_subjects = subject_file_10k[
    (subject_file_10k['Anx'] == 0) &
    (subject_file_10k['OCD'] == 0) &
    (subject_file_10k['ADHD'] == 0) &
    (subject_file_10k['ODD'] == 0) &
    (subject_file_10k['Cond'] == 0)
    ]['subjectkey'].tolist()

healthy_subjects = [subject.replace('_', '') for subject in healthy_subjects]
healthy_indices = [i for i, subject in enumerate(subject_7k_names) if subject in healthy_subjects]
print('health', len(healthy_indices))

# randomly sample 153 healthy subjects
healthy_indices_153 = random.sample(healthy_indices, 153)

# print(data['region_names'])

region_names = data['region_names'].tolist()

total_concept_regions = [
    ['AMYGDALA_LEFT', 'AMYGDALA_RIGHT', 'L_46_ROI', 'L_9-46d_ROI', 'R_46_ROI', 'R_9-46d_ROI'],
    ['AMYGDALA_LEFT', 'AMYGDALA_RIGHT', 'L_46_ROI', 'L_9-46d_ROI', 'R_46_ROI', 'R_9-46d_ROI'],
    ['THALAMUS_LEFT', 'THALAMUS_RIGHT'],
    ['THALAMUS_LEFT', 'THALAMUS_RIGHT'],
    ['L_OFC_ROI', 'L_pOFC_ROI', 'R_OFC_ROI', 'R_pOFC_ROI'],
    ['L_46_ROI', 'L_9-46d_ROI', 'R_46_ROI', 'R_9-46d_ROI'],
    [],
    ['HIPPOCAMPUS_LEFT', 'HIPPOCAMPUS_RIGHT', 'L_25_ROI', 'L_a24_ROI', 'L_a24pr_ROI', 'L_d32_ROI', 'L_p24_ROI',
     'L_p24pr_ROI', 'L_s32_ROI', 'R_25_ROI', 'R_a24_ROI', 'R_a24pr_ROI', 'R_d32_ROI', 'R_p24_ROI', 'R_p24pr_ROI',
     'R_s32_ROI'],
    ['HIPPOCAMPUS_LEFT', 'HIPPOCAMPUS_RIGHT', 'L_25_ROI', 'L_a24_ROI', 'L_a24pr_ROI', 'L_d32_ROI', 'L_p24_ROI',
     'L_p24pr_ROI', 'L_s32_ROI', 'R_25_ROI', 'R_a24_ROI', 'R_a24pr_ROI', 'R_d32_ROI', 'R_p24_ROI', 'R_p24pr_ROI',
     'R_s32_ROI'],
    ['L_V1_ROI', 'R_V1_ROI'],
    ['L_V1_ROI', 'R_V1_ROI'],
    ['L_FFC_ROI', 'L_LO1_ROI', 'R_FFC_ROI', 'R_LO1_ROI'],
    [],
    ['L_EC_ROI', 'L_H_ROI', 'L_PeEc_ROI', 'L_PreS_ROI', 'R_EC_ROI', 'R_H_ROI', 'R_PeEc_ROI', 'R_PreS_ROI'],
    [],
    ['L_FFC_ROI', 'L_LO1_ROI', 'R_FFC_ROI', 'R_LO1_ROI'],
    ['L_AVI_ROI', 'L_PI_ROI', 'R_AVI_ROI', 'R_PI_ROI'],
    ['AMYGDALA_LEFT', 'AMYGDALA_RIGHT', 'L_46_ROI', 'L_9-46d_ROI', 'R_46_ROI', 'R_9-46d_ROI'],
    [],
    ['BRAIN_STEM'],
    ['L_EC_ROI', 'L_H_ROI', 'L_PeEc_ROI', 'L_PreS_ROI', 'R_EC_ROI', 'R_H_ROI', 'R_PeEc_ROI', 'R_PreS_ROI'],
    ['AMYGDALA_LEFT', 'AMYGDALA_RIGHT', 'L_OFC_ROI', 'L_pOFC_ROI', 'R_OFC_ROI', 'R_pOFC_ROI'],
    ['L_25_ROI', 'L_a24_ROI', 'L_a24pr_ROI', 'L_d32_ROI', 'L_p24_ROI', 'L_p24pr_ROI', 'L_s32_ROI', 'R_25_ROI',
     'R_a24_ROI', 'R_a24pr_ROI', 'R_d32_ROI', 'R_p24_ROI', 'R_p24pr_ROI', 'R_s32_ROI'],
    ['BRAIN_STEM'],
    ['L_25_ROI', 'L_d32_ROI', 'L_p24pr_ROI', 'L_s32_ROI', 'R_25_ROI', 'R_d32_ROI', 'R_p24pr_ROI', 'R_s32_ROI'],
    ['L_46_ROI', 'L_9-46d_ROI', 'R_46_ROI', 'R_9-46d_ROI'],
    ['AMYGDALA_LEFT', 'AMYGDALA_RIGHT', 'BRAIN_STEM', 'HIPPOCAMPUS_LEFT', 'HIPPOCAMPUS_RIGHT', 'L_25_ROI', 'L_46_ROI',
     'L_9-46d_ROI', 'L_AVI_ROI', 'L_EC_ROI', 'L_FFC_ROI', 'L_H_ROI', 'L_LO1_ROI', 'L_OFC_ROI', 'L_PI_ROI', 'L_PeEc_ROI',
     'L_PreS_ROI', 'L_V1_ROI', 'L_a24_ROI', 'L_a24pr_ROI', 'L_d32_ROI', 'L_p24_ROI', 'L_p24pr_ROI', 'L_pOFC_ROI',
     'L_s32_ROI', 'R_25_ROI', 'R_46_ROI', 'R_9-46d_ROI', 'R_AVI_ROI', 'R_EC_ROI', 'R_FFC_ROI', 'R_H_ROI', 'R_LO1_ROI',
     'R_OFC_ROI', 'R_PI_ROI', 'R_PeEc_ROI', 'R_PreS_ROI', 'R_V1_ROI', 'R_a24_ROI', 'R_a24pr_ROI', 'R_d32_ROI',
     'R_p24_ROI', 'R_p24pr_ROI', 'R_pOFC_ROI', 'R_s32_ROI', 'THALAMUS_LEFT', 'THALAMUS_RIGHT'],
    [],
    ['L_AVI_ROI', 'L_PI_ROI', 'R_AVI_ROI', 'R_PI_ROI'],
    ['L_46_ROI', 'L_9-46d_ROI', 'R_46_ROI', 'R_9-46d_ROI'],
    ['L_OFC_ROI', 'L_pOFC_ROI', 'R_OFC_ROI', 'R_pOFC_ROI'],
]

anxiety_group_1 = [['AMYGDALA_LEFT', 'AMYGDALA_RIGHT'],
                   ['AMYGDALA_LEFT', 'AMYGDALA_RIGHT'],
                   ['L_PHA1_ROI', 'R_PHA1_ROI', 'L_PHA2_ROI', 'R_PHA2_ROI', 'L_PHA3_ROI', 'R_PHA3_ROI'],
                   [],
                   ['THALAMUS_LEFT', 'THALAMUS_RIGHT'],
                   ['L_OFC_ROI', 'R_OFC_ROI'],
                   ['L_OFC_ROI', 'R_OFC_ROI'],
                   ['L_10r_ROI', 'R_10r_ROI', 'L_9a_ROI', 'R_9a_ROI', 'L_8BM_ROI', 'R_8BM_ROI'],
                   ['L_V1_ROI', 'R_V1_ROI', 'L_V2_ROI', 'R_V2_ROI', 'L_V3_ROI', 'R_V3_ROI'],
                   ['HIPPOCAMPUS_RIGHT'],
                   ['L_24dd_ROI', 'R_24dd_ROI', 'L_24dv_ROI', 'R_24dv_ROI', 'L_23d_ROI', 'R_23d_ROI'],
                   ['L_24dd_ROI', 'R_24dd_ROI', 'L_24dv_ROI', 'R_24dv_ROI', 'L_23d_ROI', 'R_23d_ROI'],
                   ['L_9-46d_ROI', 'R_9-46d_ROI', 'L_46_ROI', 'R_46_ROI'],
                   ['L_AVI_ROI', 'R_AVI_ROI'],
                   ['L_AVI_ROI', 'R_AVI_ROI'],
                   ['L_PHA1_ROI', 'R_PHA1_ROI', 'L_PHA2_ROI', 'R_PHA2_ROI', 'L_PHA3_ROI', 'R_PHA3_ROI'],
                   [],
                   ['AMYGDALA_LEFT', 'AMYGDALA_RIGHT'],
                   [],
                   ['L_24dd_ROI', 'R_24dd_ROI', 'L_24dv_ROI', 'R_24dv_ROI', 'L_23d_ROI', 'R_23d_ROI'],
                   ['HIPPOCAMPUS_LEFT', 'HIPPOCAMPUS_RIGHT'],
                   [],
                   ['HIPPOCAMPUS_RIGHT'],
                   ['THALAMUS_LEFT', 'THALAMUS_RIGHT'],
                   [],
                   [],
                   ['L_AVI_ROI', 'R_AVI_ROI'],
                   ['L_AVI_ROI', 'R_AVI_ROI'],
                   ['L_10r_ROI', 'R_10r_ROI', 'L_9a_ROI', 'R_9a_ROI', 'L_8BM_ROI', 'R_8BM_ROI']
                   ]

anxiety_group_2 = [['L_10r_ROI', 'R_10r_ROI', 'L_9a_ROI', 'R_9a_ROI', 'L_8BM_ROI', 'R_8BM_ROI'],
                   ['L_10r_ROI', 'R_10r_ROI', 'L_9a_ROI', 'R_9a_ROI', 'L_8BM_ROI', 'R_8BM_ROI'],
                   ['L_24dd_ROI', 'R_24dd_ROI', 'L_24dv_ROI', 'R_24dv_ROI', 'L_23d_ROI', 'R_23d_ROI'],
                   [],
                   ['L_10r_ROI', 'R_10r_ROI', 'L_9a_ROI', 'R_9a_ROI', 'L_8BM_ROI', 'R_8BM_ROI'],
                   ['AMYGDALA_LEFT', 'AMYGDALA_RIGHT'],
                   ['AMYGDALA_LEFT', 'AMYGDALA_RIGHT'],
                   ['L_OFC_ROI', 'R_OFC_ROI'],
                   ['L_10r_ROI', 'R_10r_ROI', 'L_9a_ROI', 'R_9a_ROI', 'L_8BM_ROI', 'R_8BM_ROI'],
                   ['L_7m_ROI', 'R_7m_ROI'],
                   ['L_8Av_ROI', 'R_8Av_ROI', 'L_9m_ROI', 'R_9m_ROI'],
                   [],
                   ['L_24dd_ROI', 'R_24dd_ROI', 'L_24dv_ROI', 'R_24dv_ROI', 'L_23d_ROI', 'R_23d_ROI'],
                   ['AMYGDALA_LEFT', 'AMYGDALA_RIGHT'],
                   ['L_3b_ROI', 'R_3b_ROI', 'L_1_ROI', 'R_1_ROI', 'L_2_ROI', 'R_2_ROI'],
                   ['L_V1_ROI', 'R_V1_ROI', 'L_V2_ROI', 'R_V2_ROI', 'L_V3_ROI', 'R_V3_ROI'],
                   [],
                   ['HIPPOCAMPUS_LEFT', 'HIPPOCAMPUS_RIGHT'],
                   [],
                   [],
                   ['L_10r_ROI', 'R_10r_ROI', 'L_9a_ROI', 'R_9a_ROI', 'L_8BM_ROI', 'R_8BM_ROI'],
                   ['BRAIN_STEM'],
                   ['L_8Av_ROI', 'R_8Av_ROI', 'L_9m_ROI', 'R_9m_ROI'],
                   ['L_8Av_ROI', 'R_8Av_ROI', 'L_9m_ROI', 'R_9m_ROI'],
                   [],
                   [],
                   ['L_24dd_ROI', 'R_24dd_ROI', 'L_24dv_ROI', 'R_24dv_ROI', 'L_23d_ROI', 'R_23d_ROI'],
                   ['L_24dd_ROI', 'R_24dd_ROI', 'L_24dv_ROI', 'R_24dv_ROI', 'L_23d_ROI', 'R_23d_ROI'],
                   ['AMYGDALA_LEFT', 'AMYGDALA_RIGHT', 'HIPPOCAMPUS_LEFT', 'HIPPOCAMPUS_RIGHT', 'ACCUMBENS_LEFT',
                    'ACCUMBENS_RIGHT']
                   ]

ocd_group_1 = [
    ['L_OFC_ROI', 'R_OFC_ROI'],
    ['THALAMUS_LEFT', 'THALAMUS_RIGHT'],
    ['L_AVI_ROI', 'R_AVI_ROI'],
    ['L_V1_ROI', 'R_V1_ROI', 'L_V2_ROI', 'R_V2_ROI', 'L_V3_ROI', 'R_V3_ROI'],
    ['L_AVI_ROI', 'R_AVI_ROI'],
    ['CAUDATE_LEFT', 'CAUDATE_RIGHT', 'PUTAMEN_LEFT', 'PUTAMEN_RIGHT', 'PALLIDUM_LEFT', 'PALLIDUM_RIGHT'],
    ['CEREBELLUM_LEFT', 'CEREBELLUM_RIGHT'],
    ['R_OFC_ROI'],
    [],
    ['CAUDATE_LEFT', 'CAUDATE_RIGHT'],
    ['CAUDATE_LEFT', 'CAUDATE_RIGHT'],
    ['L_OFC_ROI', 'R_OFC_ROI'],
    ['L_9m_ROI', 'R_9m_ROI'],
    [],
    ['L_OFC_ROI', 'R_OFC_ROI'],
    ['L_a24pr_ROI', 'R_a24pr_ROI', 'L_a32pr_ROI', 'R_a32pr_ROI'],
    ['L_OFC_ROI', 'R_OFC_ROI'],
    ['L_STGa_ROI', 'R_STGa_ROI'],
    [],
    ['L_a24pr_ROI', 'R_a24pr_ROI', 'L_a32pr_ROI', 'R_a32pr_ROI'],
    ['L_AVI_ROI', 'R_AVI_ROI'],
    ['CEREBELLUM_LEFT', 'CEREBELLUM_RIGHT'],
    ['CEREBELLUM_LEFT', 'CEREBELLUM_RIGHT'],
    [],
    ['R_8Av_ROI'],
    ['L_9m_ROI', 'R_9m_ROI'],
    ['L_V1_ROI', 'R_V1_ROI', 'L_V2_ROI', 'R_V2_ROI', 'L_V3_ROI', 'R_V3_ROI']
]

ocd_group_2 = [
    ['THALAMUS_LEFT', 'THALAMUS_RIGHT'],
    ['L_OFC_ROI', 'R_OFC_ROI'],
    ['L_9m_ROI', 'R_9m_ROI'],
    ['L_a24pr_ROI', 'R_a24pr_ROI', 'L_a32pr_ROI', 'R_a32pr_ROI'],
    ['L_a24pr_ROI', 'R_a24pr_ROI', 'L_a32pr_ROI', 'R_a32pr_ROI'],
    ['L_9m_ROI', 'R_9m_ROI'],
    ['L_9m_ROI', 'R_9m_ROI'],
    ['THALAMUS_LEFT', 'THALAMUS_RIGHT'],
    [],
    ['L_9m_ROI', 'R_9m_ROI'],
    ['L_9m_ROI', 'R_9m_ROI'],
    ['L_a24pr_ROI', 'R_a24pr_ROI', 'L_a32pr_ROI', 'R_a32pr_ROI'],
    ['THALAMUS_LEFT', 'THALAMUS_RIGHT'],
    ['L_9m_ROI', 'R_9m_ROI'],
    ['CAUDATE_LEFT', 'CAUDATE_RIGHT', 'PUTAMEN_LEFT', 'PUTAMEN_RIGHT', 'PALLIDUM_LEFT', 'PALLIDUM_RIGHT'],
    [],
    ['L_a24pr_ROI', 'R_a24pr_ROI', 'L_a32pr_ROI', 'R_a32pr_ROI'],
    [],
    [],
    [],
    [],
    [],
    [],
    [],
    ['THALAMUS_LEFT', 'THALAMUS_RIGHT'],
    ['CAUDATE_LEFT', 'CAUDATE_RIGHT', 'PUTAMEN_LEFT', 'PUTAMEN_RIGHT', 'PALLIDUM_LEFT', 'PALLIDUM_RIGHT'],
    []
]

############################################
# Concept subgraph similarity computation  #
############################################

# Toggle to compute and save concept similarity matrix, then exit
COMPUTE_CONCEPT_SIMILARITY = True

def _safe_abs_no_diag(mat: np.ndarray) -> np.ndarray:
    m = np.nan_to_num(mat, nan=0.0)
    m = np.abs(m)
    # remove self-loops
    try:
        np.fill_diagonal(m, 0.0)
    except Exception:
        pass
    return m

def _hist_embedding_from_adj(adj: np.ndarray, num_bins: int = 32) -> np.ndarray:
    # Use upper triangle without diagonal to avoid double counting
    n = adj.shape[0]
    if n <= 1:
        return np.zeros(num_bins, dtype=np.float32)
    tri_vals = adj[np.triu_indices(n, k=1)]
    # Histogram over [0, 1] range (weights already abs); clip in case of numeric spill
    tri_vals = np.clip(tri_vals, 0.0, 1.0)
    hist, _ = np.histogram(tri_vals, bins=num_bins, range=(0.0, 1.0))
    hist = hist.astype(np.float32)
    s = hist.sum()
    if s > 0:
        hist = hist / s
    return hist

def _build_concept_adj_from_full(adj_full: np.ndarray, idx1: list, idx2: list) -> np.ndarray:
    if len(idx1) == 0 or len(idx2) == 0:
        return np.zeros((len(idx1) + len(idx2), len(idx1) + len(idx2)), dtype=np.float32)
    combined = idx1 + idx2
    sub = adj_full[np.ix_(combined, combined)].copy()
    sub = np.nan_to_num(sub, nan=0.0)
    sub = np.abs(sub)
    # zero within-group blocks, keep only cross-group connectivity
    g1 = len(idx1)
    if g1 > 0:
        sub[:g1, :g1] = 0.0
    g2 = len(idx2)
    if g2 > 0:
        sub[g1:, g1:] = 0.0
    # remove diagonal for safety
    try:
        np.fill_diagonal(sub, 0.0)
    except Exception:
        pass
    return sub

if COMPUTE_CONCEPT_SIMILARITY:
    # The actual computation is performed later (after GCN is defined)
    pass

print(data['rsFC_array_n7844'].shape)

for group_1_region, group_2_region in zip(anxiety_group_1, anxiety_group_2):
    if len(group_1_region) == 0 or len(group_2_region) == 0:
        print('N/A')
        continue

    # find the indices of the regions in the concept according to region_names
    indices_1 = [region_names.index(region) for region in group_1_region if region in region_names]
    indices_2 = [region_names.index(region) for region in group_2_region if region in region_names]
    # print(indices)
    # print(len(indices_1), len(indices_2))

    # extract the values from the data such that the first dimension is the indices_1 and the second dimension is the indices_2
    values_1 = data['rsFC_array_n7844'][indices_1, :, :][:, indices_2, :]

    # if
    values_2 = data['rsFC_array_n7844'][indices_2, :, :][:, indices_1, :]

    # threshold = 0.6
    sample = data['rsFC_array_n7844'][np.array(indices_1 + indices_2), :, :][:, np.array(indices_1 + indices_2), :]

    # set nan values to 0
    sample = np.nan_to_num(sample, nan=0.0)
    values_1 = np.nan_to_num(values_1, nan=0.0)
    values_2 = np.nan_to_num(values_2, nan=0.0)

    adj_matrix = np.abs(sample)

    # set
    adj_matrix[list(range(len(indices_1))), :, :][:, list(range(len(indices_1), len(indices_1 + indices_2))), :] = 0
    adj_matrix[list(range(len(indices_1), len(indices_1 + indices_2))), :, :][:, list(range(len(indices_1))), :] = 0

    # print(adj_matrix[:,:,0])

    # set values within indices_1 to 0
    # for i in range(len(indices_1)):
    #   adj_matrix[list(range(len(indices_1))), list(range(len(indices_1))), :] = 0
    #    adj_matrix[list(range(len(indices_1))), list(range(len(indices_1))), :] = 0

    # Create graph
    # G = nx.from_numpy_array(np.mean(adj_matrix, axis=2))
    # pos = nx.spring_layout(G, seed=42)
    #
    # plt.figure(figsize=(10, 10))
    #
    ## remove self-loops
    # G.remove_edges_from(nx.selfloop_edges(G))
    #
    # nx.draw_networkx_nodes(G, pos, node_size=20)
    # nx.draw_networkx_edges(G, pos, alpha=0.4)
    # plt.title("Functional Connectivity Graph (Threshold > 0.6)")
    # plt.axis('off')
    #
    ##sve
    # plt.savefig("functional_connectivity_graph.png", dpi=300)
    # plt.show()

    # remove self-loops
    # for j in range(len(indices)):
    #    values[j, j, :] = 0

    # print(values.shape)

    # average

    avg = (np.mean(values_1[:, :, anx_indices_153]) + np.mean(values_2[:, :, anx_indices_153])) / 2

    print(avg)

print(anx_indices_153[0])
print(data['subject_list_n7844_ge600s'][anx_indices_153[0]])

print(healthy_indices_153[1])
print(data['subject_list_n7844_ge600s'][healthy_indices_153[1]])

# implement a 2-layer GCN
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data

# Feature flags to control expensive computations
FEATURES_CFG = {
    'clustering': False,  # nx.clustering (moderate)
    'betweenness': False,  # nx.betweenness_centrality (expensive)
    'eigenvector': False,  # nx.eigenvector_centrality_numpy (expensive for large graphs)
    'pagerank': False,  # nx.pagerank (can be expensive)
    'avg_neighbor_degree': True,  # nx.average_neighbor_degree (moderate)
    'identity_onehot': True  # append per-node one-hot features (very high dimensional)
}

# Training configuration to improve generalization
TRAIN_CFG = {
    'dropedge_p': 0.2,  # probability to drop each edge during training
    'dropout_p': 0.5,  # node embedding dropout
    'label_smoothing': 0.1,  # cross-entropy label smoothing
    'patience': 20,  # early stopping patience (epochs)
    'eval_every': 1  # evaluate validation every N epochs
}

# Contrastive pretraining configuration
PRETRAIN_CFG = {
    'enable': True,  # run self-supervised pretraining before supervised learning
    'epochs': 1,  # number of contrastive epochs
    'batch_size': 64,  # number of graphs per contrastive batch
    'temperature': 0.2,  # NT-Xent temperature
    'edge_drop_p': 0.2,  # augmentation: probability to drop each edge
    'feat_mask_p': 0.1  # augmentation: probability to mask each node feature
}
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


class GCN(nn.Module):
    # GCN that produces node embeddings
    def __init__(self, num_features, hidden_dim=32, dropout_p=0.5, dropedge_p=0.0):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(num_features, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.dropout_p = dropout_p
        self.dropedge_p = dropedge_p

    def forward(self, x, edge_index, edge_weight=None):
        # DropEdge: randomly drop edges during training to regularize
        if self.training and edge_index is not None and self.dropedge_p > 0.0:
            num_edges = edge_index.size(1)
            if num_edges > 0:
                keep_mask = (torch.rand(num_edges, device=edge_index.device) >= self.dropedge_p)
                if keep_mask.sum() > 0:
                    edge_index = edge_index[:, keep_mask]
                    if edge_weight is not None:
                        edge_weight = edge_weight[keep_mask]
        x = self.conv1(x, edge_index, edge_weight=edge_weight)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, training=self.training, p=self.dropout_p)
        x = self.conv2(x, edge_index, edge_weight=edge_weight)
        x = self.bn2(x)
        x = F.relu(x)
        x = F.dropout(x, training=self.training, p=self.dropout_p)
        return x


class GraphClassifier(nn.Module):
    def __init__(self, num_features, hidden_dim=64, num_classes=2):
        super(GraphClassifier, self).__init__()
        self.gcn = GCN(num_features, hidden_dim, dropout_p=TRAIN_CFG['dropout_p'], dropedge_p=TRAIN_CFG['dropedge_p'])
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, edge_index, edge_weight=None):
        node_embeddings = self.gcn(x, edge_index, edge_weight)
        graph_embedding = node_embeddings.mean(dim=0)
        logits = self.classifier(graph_embedding)
        return logits


# -------------------------------
# Concept similarity using GCN
# -------------------------------
def build_pyg_from_adj_np(adj_np: np.ndarray, node_index_list=None, global_num_nodes: int = None):
    adj = torch.tensor(adj_np, dtype=torch.float)
    num_nodes = adj.size(0)
    adj_nonneg = adj.abs()
    try:
        adj_nonneg.fill_diagonal_(0.0)
    except Exception:
        pass

    # Build NetworkX graph for structural features (weights carried in 'weight')
    A = adj_nonneg.detach().cpu().numpy()
    try:
        import numpy as _np
        _np.fill_diagonal(A, 0.0)
    except Exception:
        pass
    G = nx.from_numpy_array(A)

    # Core features matching training pipeline
    deg_weighted = adj_nonneg.sum(dim=1, keepdim=True)
    deg_binary = (adj_nonneg > 0).sum(dim=1, keepdim=True).float()

    if FEATURES_CFG.get('clustering', True):
        clustering_dict = nx.clustering(G, weight='weight')
        clustering = torch.tensor([clustering_dict.get(i, 0.0) for i in range(num_nodes)], dtype=torch.float).unsqueeze(1)
    else:
        clustering = torch.zeros((num_nodes, 1), dtype=torch.float)

    if FEATURES_CFG.get('betweenness', False):
        betweenness_dict = nx.betweenness_centrality(G, weight='weight', normalized=True)
        betweenness = torch.tensor([betweenness_dict.get(i, 0.0) for i in range(num_nodes)], dtype=torch.float).unsqueeze(1)
    else:
        betweenness = torch.zeros((num_nodes, 1), dtype=torch.float)

    if FEATURES_CFG.get('eigenvector', False):
        try:
            eigenvector_dict = nx.eigenvector_centrality_numpy(G, weight='weight')
            eigenvector = torch.tensor([eigenvector_dict.get(i, 0.0) for i in range(num_nodes)], dtype=torch.float).unsqueeze(1)
        except Exception:
            eigenvector = torch.zeros((num_nodes, 1), dtype=torch.float)
    else:
        eigenvector = torch.zeros((num_nodes, 1), dtype=torch.float)

    if FEATURES_CFG.get('pagerank', False):
        try:
            pagerank_dict = nx.pagerank(G, weight='weight', alpha=0.85, max_iter=1000, tol=1.0e-06)
        except Exception:
            pagerank_dict = {i: 0.0 for i in range(num_nodes)}
        pagerank = torch.tensor([pagerank_dict.get(i, 0.0) for i in range(num_nodes)], dtype=torch.float).unsqueeze(1)
    else:
        pagerank = torch.zeros((num_nodes, 1), dtype=torch.float)

    if FEATURES_CFG.get('avg_neighbor_degree', True):
        avg_neighbor_deg_dict = nx.average_neighbor_degree(G, weight='weight')
        avg_neighbor_degree = torch.tensor([avg_neighbor_deg_dict.get(i, 0.0) for i in range(num_nodes)], dtype=torch.float).unsqueeze(1)
    else:
        avg_neighbor_degree = torch.zeros((num_nodes, 1), dtype=torch.float)

    feature_tensors = [
        deg_weighted,
        deg_binary,
        clustering,
        betweenness,
        eigenvector,
        pagerank,
        avg_neighbor_degree
    ]
    if FEATURES_CFG.get('identity_onehot', False):
        if global_num_nodes is None or node_index_list is None or len(node_index_list) != num_nodes:
            # Fallback to local one-hot (may break if model expects global width)
            one_hot = torch.eye(num_nodes, dtype=torch.float)
        else:
            one_hot = torch.zeros((num_nodes, global_num_nodes), dtype=torch.float)
            idx_tensor = torch.tensor(node_index_list, dtype=torch.long).view(-1, 1)
            one_hot.scatter_(1, idx_tensor, 1.0)
        feature_tensors.append(one_hot)
    x = torch.cat(feature_tensors, dim=1)

    edge_index = (adj_nonneg > 0).nonzero(as_tuple=False).t().contiguous().long()
    edge_weight = adj_nonneg[edge_index[0], edge_index[1]]
    return Data(x=x, edge_index=edge_index, edge_weight=edge_weight)


def compute_gcn_graph_embedding(model: GCN, adj_np: np.ndarray, node_index_list=None, global_num_nodes: int = None) -> torch.Tensor:
    d = build_pyg_from_adj_np(adj_np, node_index_list=node_index_list, global_num_nodes=global_num_nodes)
    d = d.to(device)
    model.eval()
    with torch.no_grad():
        node_embeddings = model(d.x, d.edge_index, d.edge_weight)
        g_emb = node_embeddings.mean(dim=0)
    return g_emb

# Build graph classification dataset using anx (positive=1) and healthy (negative=0)
def build_sample(index: int):
    adj_matrix_total = data['rsFC_array_n7844']
    adj = torch.tensor(adj_matrix_total[:, :, index], dtype=torch.float)
    num_nodes = adj.size(0)

    # Use non-negative adjacency for graph-theoretic measures and structure
    adj_nonneg = adj.abs()
    # Remove self-loops
    try:
        adj_nonneg.fill_diagonal_(0.0)
    except Exception:
        pass

    # Build NetworkX graph for structural features (weights carried in 'weight')
    A = adj_nonneg.detach().cpu().numpy()
    try:
        import numpy as _np
        _np.fill_diagonal(A, 0.0)
    except Exception:
        pass
    G = nx.from_numpy_array(A)

    # Core features
    deg_weighted = adj_nonneg.sum(dim=1, keepdim=True)
    deg_binary = (adj_nonneg > 0).sum(dim=1, keepdim=True).float()

    # Clustering coefficient (weighted)
    if FEATURES_CFG.get('clustering', True):
        clustering_dict = nx.clustering(G, weight='weight')
        clustering = torch.tensor([clustering_dict.get(i, 0.0) for i in range(num_nodes)], dtype=torch.float).unsqueeze(
            1)
    else:
        clustering = torch.zeros((num_nodes, 1), dtype=torch.float)

    # Betweenness centrality (weighted)
    if FEATURES_CFG.get('betweenness', False):
        betweenness_dict = nx.betweenness_centrality(G, weight='weight', normalized=True)
        betweenness = torch.tensor([betweenness_dict.get(i, 0.0) for i in range(num_nodes)],
                                   dtype=torch.float).unsqueeze(1)
    else:
        betweenness = torch.zeros((num_nodes, 1), dtype=torch.float)

    # Eigenvector centrality (weighted, numpy backend for stability)
    if FEATURES_CFG.get('eigenvector', False):
        try:
            eigenvector_dict = nx.eigenvector_centrality_numpy(G, weight='weight')
            eigenvector = torch.tensor([eigenvector_dict.get(i, 0.0) for i in range(num_nodes)],
                                       dtype=torch.float).unsqueeze(1)
        except Exception:
            eigenvector = torch.zeros((num_nodes, 1), dtype=torch.float)
    else:
        eigenvector = torch.zeros((num_nodes, 1), dtype=torch.float)

    # PageRank (weighted)
    if FEATURES_CFG.get('pagerank', False):
        try:
            pagerank_dict = nx.pagerank(G, weight='weight', alpha=0.85, max_iter=1000, tol=1.0e-06)
        except Exception:
            pagerank_dict = {i: 0.0 for i in range(num_nodes)}
        pagerank = torch.tensor([pagerank_dict.get(i, 0.0) for i in range(num_nodes)], dtype=torch.float).unsqueeze(1)
    else:
        pagerank = torch.zeros((num_nodes, 1), dtype=torch.float)

    # Average neighbor degree (weighted)
    if FEATURES_CFG.get('avg_neighbor_degree', True):
        avg_neighbor_deg_dict = nx.average_neighbor_degree(G, weight='weight')
        avg_neighbor_degree = torch.tensor([avg_neighbor_deg_dict.get(i, 0.0) for i in range(num_nodes)],
                                           dtype=torch.float).unsqueeze(1)
    else:
        avg_neighbor_degree = torch.zeros((num_nodes, 1), dtype=torch.float)

    # Concatenate features: [deg_w, deg_bin, clustering, betweenness, eigenvector, pagerank, avg_neighbor_degree, (optional) identity]
    feature_tensors = [
        deg_weighted,
        deg_binary,
        clustering,
        betweenness,
        eigenvector,
        pagerank,
        avg_neighbor_degree
    ]
    if FEATURES_CFG.get('identity_onehot', False):
        one_hot = torch.eye(num_nodes, dtype=torch.float)
        feature_tensors.append(one_hot)
    x = torch.cat(feature_tensors, dim=1)

    # Per-graph feature standardization
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, keepdim=True)
    x = (x - mean) / (std + 1e-6)

    # Graph structure
    edge_index = (adj_nonneg > 0).nonzero(as_tuple=False).t().contiguous().long()
    edge_weight = adj_nonneg[edge_index[0], edge_index[1]]
    valid_mask = (edge_index[0] < num_nodes) & (edge_index[1] < num_nodes)
    if valid_mask.numel() != 0 and not bool(valid_mask.all()):
        edge_index = edge_index[:, valid_mask]
        edge_weight = edge_weight[valid_mask]
    return Data(x=x, edge_index=edge_index, edge_weight=edge_weight)


positive_indices = anx_indices_153
negative_indices = healthy_indices[:153]

dataset = []
for idx in tqdm(positive_indices, desc="Building positive graphs", unit="graph"):
    d = build_sample(idx)
    d.y = 1
    dataset.append(d)
for idx in tqdm(negative_indices, desc="Building negative graphs", unit="graph"):
    d = build_sample(idx)
    d.y = 0
    dataset.append(d)

random.shuffle(dataset)

# Move entire dataset to device once
for i in range(len(dataset)):
    dataset[i] = dataset[i].to(device)

# Stratified 80/20 split into train/test
pos_data = [d for d in dataset if d.y == 1]
neg_data = [d for d in dataset if d.y == 0]

random.shuffle(pos_data)
random.shuffle(neg_data)
split_pos = int(0.9 * len(pos_data))
split_neg = int(0.9 * len(neg_data))
train_dataset = pos_data[:split_pos] + neg_data[:split_neg]
test_dataset = pos_data[split_pos:] + neg_data[split_neg:]
random.shuffle(train_dataset)
random.shuffle(test_dataset)

# Initialize classifier
num_node_features = dataset[0].x.size(1)
model = GraphClassifier(num_features=num_node_features, hidden_dim=64, num_classes=2).to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

# Train and log loss/accuracy
num_epochs = 5
model.train()
epoch_losses = []
epoch_accuracies = []
epoch_aucs = []


# -------------------------------
# Contrastive pretraining (GraphCL-style)
# -------------------------------
def graph_augment(d: Data, edge_drop_p: float, feat_mask_p: float) -> Data:
    # Edge dropout
    edge_index = d.edge_index.clone()
    edge_weight = d.edge_weight.clone() if d.edge_weight is not None else None
    num_edges = edge_index.size(1)
    if num_edges > 0 and edge_drop_p > 0.0:
        keep_mask = (torch.rand(num_edges, device=edge_index.device) >= edge_drop_p)
        if keep_mask.sum() > 0:
            edge_index = edge_index[:, keep_mask]
            if edge_weight is not None:
                edge_weight = edge_weight[keep_mask]
    # Feature masking
    x = d.x.clone()
    if feat_mask_p > 0.0:
        mask = (torch.rand_like(x) < feat_mask_p)
        x = x.masked_fill(mask, 0.0)
    return Data(x=x, edge_index=edge_index, edge_weight=edge_weight)


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, proj_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(inplace=True),
            nn.Linear(in_dim, proj_dim)
        )

    def forward(self, x):
        return self.net(x)


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    # z1, z2: [B, D] already L2-normalized
    batch_size = z1.size(0)
    z = torch.cat([z1, z2], dim=0)  # [2B, D]
    sim = torch.mm(z, z.t()) / temperature  # [2B, 2B]
    # mask self-similarity
    logits_mask = (~torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)).float()
    sim = sim - 1e9 * (1 - logits_mask)
    # positives: diagonal of upper-right and lower-left blocks
    labels = torch.cat([torch.arange(batch_size, 2 * batch_size), torch.arange(0, batch_size)], dim=0).to(z.device)
    loss = F.cross_entropy(sim, labels)
    return loss


if PRETRAIN_CFG['enable']:
    model.train()
    proj_head = ProjectionHead(in_dim=model.classifier.in_features).to(device)
    contrastive_params = list(model.gcn.parameters()) + list(proj_head.parameters())
    pre_opt = optim.Adam(contrastive_params, lr=0.001, weight_decay=1e-4)
    from math import ceil

    num_batches = ceil(len(dataset) / max(1, PRETRAIN_CFG['batch_size']))
    for epoch in range(PRETRAIN_CFG['epochs']):
        epoch_loss = 0.0
        # sample batches
        for _ in range(num_batches):
            batch_graphs = random.choices(dataset, k=min(PRETRAIN_CFG['batch_size'], len(dataset)))
            g1_embeddings = []
            g2_embeddings = []
            for d in batch_graphs:
                # two augmented views
                v1 = graph_augment(d, PRETRAIN_CFG['edge_drop_p'], PRETRAIN_CFG['feat_mask_p'])
                v2 = graph_augment(d, PRETRAIN_CFG['edge_drop_p'], PRETRAIN_CFG['feat_mask_p'])
                # forward to graph embeddings
                h1 = model.gcn(v1.x, v1.edge_index, v1.edge_weight).mean(dim=0)
                h2 = model.gcn(v2.x, v2.edge_index, v2.edge_weight).mean(dim=0)
                g1_embeddings.append(h1)
                g2_embeddings.append(h2)
            h1 = torch.stack(g1_embeddings, dim=0)
            h2 = torch.stack(g2_embeddings, dim=0)
            z1 = F.normalize(proj_head(h1), dim=1)
            z2 = F.normalize(proj_head(h2), dim=1)
            loss = nt_xent_loss(z1, z2, temperature=PRETRAIN_CFG['temperature'])
            pre_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(contrastive_params, max_norm=2.0)
            pre_opt.step()
            epoch_loss += loss.item()
        if (epoch + 1) % 5 == 0:
            print(
                f"[Pretrain] Epoch {epoch + 1}/{PRETRAIN_CFG['epochs']} - Contrastive Loss: {epoch_loss / max(1, num_batches):.4f}")


def evaluate(dataset_split, model, device):
    model.eval()
    correct = 0
    total = 0
    y_true = []
    y_scores = []
    y_pred = []
    with torch.no_grad():
        for d in dataset_split:
            logits = model(d.x, d.edge_index, d.edge_weight).unsqueeze(0)
            pred = logits.argmax(dim=1)
            correct += int(pred.item() == d.y)
            total += 1
            prob_pos = torch.softmax(logits, dim=1)[0, 1].item()
            y_true.append(int(d.y))
            y_scores.append(float(prob_pos))
            y_pred.append(int(pred.item()))
    acc = correct / max(total, 1)
    auc = roc_auc_score(y_true, y_scores) if len(set(y_true)) == 2 else float('nan')
    if len(set(y_true)) == 2:
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
    else:
        precision = float('nan')
        recall = float('nan')
    model.train()
    return acc, auc, precision, recall


for epoch in range(num_epochs):
    total_loss = 0.0
    correct = 0
    total = 0
    y_true = []
    y_scores = []
    y_pred = []

    # Build balanced mini-batches: 100 batches/epoch, equal pos/neg per batch
    pos_train = [d for d in train_dataset if d.y == 1]
    neg_train = [d for d in train_dataset if d.y == 0]
    batch_size_per_class = max(1, min(len(pos_train), len(neg_train), 16))

    for _ in range(100):
        batch = random.choices(pos_train, k=batch_size_per_class) + \
                random.choices(neg_train, k=batch_size_per_class)
        random.shuffle(batch)

        batch_loss = 0.0
        for d in batch:
            optimizer.zero_grad()
            logits = model(d.x, d.edge_index, d.edge_weight).unsqueeze(0)
            target = torch.tensor([d.y], device=device)
            loss = F.cross_entropy(logits, target, label_smoothing=TRAIN_CFG['label_smoothing'])
            loss.backward()

            optimizer.step()

            batch_loss += loss.item()
            pred = logits.argmax(dim=1)
            correct += int(pred.item() == d.y)
            total += 1
            prob_pos = torch.softmax(logits, dim=1)[0, 1].item()
            y_true.append(int(d.y))
            y_scores.append(float(prob_pos))
            y_pred.append(int(pred.item()))

        total_loss += (batch_loss / max(len(batch), 1))

    avg_loss = total_loss / 100.0
    acc = correct / max(total, 1)
    if len(set(y_true)) == 2:
        auc = roc_auc_score(y_true, y_scores)
        train_precision = precision_score(y_true, y_pred, zero_division=0)
        train_recall = recall_score(y_true, y_pred, zero_division=0)
    else:
        auc = float('nan')
        train_precision = float('nan')
        train_recall = float('nan')
    epoch_losses.append(avg_loss)
    epoch_accuracies.append(acc)
    epoch_aucs.append(auc)
    if (epoch + 1) % 5 == 0:
        test_acc, test_auc, test_precision, test_recall = evaluate(test_dataset, model, device)
        print(
            f"Epoch {epoch + 1}/{num_epochs} - Loss: {avg_loss:.4f} - Train Acc: {acc:.4f} - Train AUC: {auc:.4f} - Train P: {train_precision:.4f} - Train R: {train_recall:.4f} - Test Acc: {test_acc:.4f} - Test AUC: {test_auc:.4f} - Test P: {test_precision:.4f} - Test R: {test_recall:.4f}")

    # Save model every 100 epochs
    if (epoch + 1) % 100 == 0:
        ckpt_path = f"./model_epoch_{epoch + 1}.pt"
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'num_node_features': num_node_features
        }, ckpt_path)

# Plot loss curve and training accuracy
plt.figure(figsize=(8, 4))
plt.plot(epoch_losses, label='Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss')
plt.legend()
plt.tight_layout()
plt.show()
plt.figure(figsize=(8, 4))
plt.plot(epoch_accuracies, label='Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training Accuracy')
plt.ylim(0, 1)
plt.legend()
plt.tight_layout()
plt.show()

# If requested, compute concept similarities using the trained (or randomly initialized) GCN as embedder
if COMPUTE_CONCEPT_SIMILARITY:
    # Build concept index pairs (skip empty groups)
    concept_pairs = []
    for g1, g2 in zip(anxiety_group_1, anxiety_group_2):
        if len(g1) == 0 or len(g2) == 0:
            continue
        idx1 = [region_names.index(r) for r in g1 if r in region_names]
        idx2 = [region_names.index(r) for r in g2 if r in region_names]
        if len(idx1) == 0 or len(idx2) == 0:
            continue
        concept_pairs.append((idx1, idx2))

    num_concepts = len(concept_pairs)
    subject_indices = list(dict.fromkeys(list(anx_indices_153) + list(healthy_indices[:153])))
    similarity_matrix = np.zeros((len(subject_indices), num_concepts), dtype=np.float32)

    # Use the GCN backbone inside current classifier for embeddings
    gcn_backbone = model.gcn if 'model' in globals() else GCN(num_node_features, hidden_dim=64, dropout_p=TRAIN_CFG['dropout_p'], dropedge_p=TRAIN_CFG['dropedge_p']).to(device)
    global_N = data['rsFC_array_n7844'].shape[0]

    for row_i, s in enumerate(tqdm(subject_indices, desc='GCN concept similarity per subject')):
        full_adj = data['rsFC_array_n7844'][:, :, s]
        full_adj = np.nan_to_num(full_adj, nan=0.0)
        full_adj = np.abs(full_adj)
        try:
            np.fill_diagonal(full_adj, 0.0)
        except Exception:
            pass
        node_index_list_full = list(range(global_N))
        full_emb_t = compute_gcn_graph_embedding(gcn_backbone, full_adj, node_index_list=node_index_list_full, global_num_nodes=global_N)
        full_emb = full_emb_t.detach().cpu().numpy()
        full_norm = np.linalg.norm(full_emb) + 1e-8

        for c_idx, (idx1, idx2) in enumerate(concept_pairs):
            sub_adj = _build_concept_adj_from_full(full_adj, idx1, idx2)
            node_index_list_sub = idx1 + idx2
            sub_emb_t = compute_gcn_graph_embedding(gcn_backbone, sub_adj, node_index_list=node_index_list_sub, global_num_nodes=global_N)
            sub_emb = sub_emb_t.detach().cpu().numpy()
            sub_norm = np.linalg.norm(sub_emb) + 1e-8
            sim = float(np.dot(full_emb, sub_emb) / (full_norm * sub_norm))
            similarity_matrix[row_i, c_idx] = sim

    out_npy = './anxiety_concept_similarity_matrix_gcn.npy'
    np.save(out_npy, similarity_matrix)
    meta = {
        'subject_ids': [data['subject_list_n7844_ge600s'][i] for i in subject_indices],
        'subject_indices': subject_indices,
        'embedder': 'GCN(mean_pool)',
        'concept_count': num_concepts,
        'concept_region_indices': concept_pairs,
        'anxiety_group_1': anxiety_group_1,
        'anxiety_group_2': anxiety_group_2,
    }
    with open('./anxiety_concept_similarity_meta_gcn.pkl', 'wb') as f:
        pkl.dump(meta, f)
    print(f"Saved GCN similarity matrix to {out_npy} with shape {similarity_matrix.shape}")
    print("Saved metadata to ./anxiety_concept_similarity_meta_gcn.pkl")
    sys.exit(0)

plt.figure(figsize=(8, 4))
plt.plot(epoch_aucs, label='AUC-ROC')
plt.xlabel('Epoch')
plt.ylabel('AUC')
plt.title('Training AUC-ROC')
plt.ylim(0, 1)
plt.legend()
plt.tight_layout()
plt.show()
