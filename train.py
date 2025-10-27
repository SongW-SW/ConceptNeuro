
import pickle as pkl
import random

import numpy as np
from numpy.ma.core import indices

import matplotlib.pyplot as plt
import networkx as nx

# disable warnings
import warnings
warnings.filterwarnings("ignore")


def draw_figre():
    # If `data` is a list of arrays
    sample = data['rsFC_array_n7844'][:,:,0]  # Choose one sample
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

    #sve
    plt.savefig("functional_connectivity_graph.png", dpi=300)
    plt.show()


def load_r_data(file_path):
    import rpy2.robjects as robjects
    from rpy2.robjects import r, globalenv

    robjects.r['load']('./data/rsFC_03mm_glasser_379x379xn7844.RData')

    # List all loaded variable names
    var_names = robjects.r['ls']()
    print("Loaded variables:", var_names)

    total_data=dict()
    for name in var_names:
        print(f"Variable: {name}, Type: {type(globalenv[name])}")
        py_obj = np.array(globalenv[name])
        total_data[name] =py_obj

        print(py_obj.shape)

    #save it
    with open('./data/FC_data.pkl', 'wb') as f:
        pkl.dump(total_data, f)





data= pkl.load(open('./data/FC_data.pkl', 'rb'))

print(data.keys())
print(data['subject_list_n7844_ge600s'])
print(data['rsFC_array_n7844'].shape)

subject_7k_names= set(data['subject_list_n7844_ge600s'])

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



#print(subject_file.keys())
#print(anx_subjects[:20])
print(len(ocd_indices))



subject_file_10k= pd.read_csv('./abcd_diagnosis_sum_baseline_n11976.csv')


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

ADHA_subjects= subject_file_10k[subject_file_10k['ADHD'] == 1]['subjectkey'].tolist()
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
print('health',len(healthy_indices))

# randomly sample 153 healthy subjects
healthy_indices_153= random.sample(healthy_indices, 153)

print(1/0)

#print(data['region_names'])

region_names = data['region_names'].tolist()


total_concept_regions=[
['AMYGDALA_LEFT', 'AMYGDALA_RIGHT', 'L_46_ROI', 'L_9-46d_ROI', 'R_46_ROI', 'R_9-46d_ROI'],
['AMYGDALA_LEFT', 'AMYGDALA_RIGHT', 'L_46_ROI', 'L_9-46d_ROI', 'R_46_ROI', 'R_9-46d_ROI'],
['THALAMUS_LEFT', 'THALAMUS_RIGHT'],
['THALAMUS_LEFT', 'THALAMUS_RIGHT'],
['L_OFC_ROI', 'L_pOFC_ROI', 'R_OFC_ROI', 'R_pOFC_ROI'],
['L_46_ROI', 'L_9-46d_ROI', 'R_46_ROI', 'R_9-46d_ROI'],
[],
['HIPPOCAMPUS_LEFT', 'HIPPOCAMPUS_RIGHT', 'L_25_ROI', 'L_a24_ROI', 'L_a24pr_ROI', 'L_d32_ROI', 'L_p24_ROI', 'L_p24pr_ROI', 'L_s32_ROI', 'R_25_ROI', 'R_a24_ROI', 'R_a24pr_ROI', 'R_d32_ROI', 'R_p24_ROI', 'R_p24pr_ROI', 'R_s32_ROI'],
['HIPPOCAMPUS_LEFT', 'HIPPOCAMPUS_RIGHT', 'L_25_ROI', 'L_a24_ROI', 'L_a24pr_ROI', 'L_d32_ROI', 'L_p24_ROI', 'L_p24pr_ROI', 'L_s32_ROI', 'R_25_ROI', 'R_a24_ROI', 'R_a24pr_ROI', 'R_d32_ROI', 'R_p24_ROI', 'R_p24pr_ROI', 'R_s32_ROI'],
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
['L_25_ROI', 'L_a24_ROI', 'L_a24pr_ROI', 'L_d32_ROI', 'L_p24_ROI', 'L_p24pr_ROI', 'L_s32_ROI', 'R_25_ROI', 'R_a24_ROI', 'R_a24pr_ROI', 'R_d32_ROI', 'R_p24_ROI', 'R_p24pr_ROI', 'R_s32_ROI'],
['BRAIN_STEM'],
['L_25_ROI', 'L_d32_ROI', 'L_p24pr_ROI', 'L_s32_ROI', 'R_25_ROI', 'R_d32_ROI', 'R_p24pr_ROI', 'R_s32_ROI'],
['L_46_ROI', 'L_9-46d_ROI', 'R_46_ROI', 'R_9-46d_ROI'],
['AMYGDALA_LEFT', 'AMYGDALA_RIGHT', 'BRAIN_STEM', 'HIPPOCAMPUS_LEFT', 'HIPPOCAMPUS_RIGHT', 'L_25_ROI', 'L_46_ROI', 'L_9-46d_ROI', 'L_AVI_ROI', 'L_EC_ROI', 'L_FFC_ROI', 'L_H_ROI', 'L_LO1_ROI', 'L_OFC_ROI', 'L_PI_ROI', 'L_PeEc_ROI', 'L_PreS_ROI', 'L_V1_ROI', 'L_a24_ROI', 'L_a24pr_ROI', 'L_d32_ROI', 'L_p24_ROI', 'L_p24pr_ROI', 'L_pOFC_ROI', 'L_s32_ROI', 'R_25_ROI', 'R_46_ROI', 'R_9-46d_ROI', 'R_AVI_ROI', 'R_EC_ROI', 'R_FFC_ROI', 'R_H_ROI', 'R_LO1_ROI', 'R_OFC_ROI', 'R_PI_ROI', 'R_PeEc_ROI', 'R_PreS_ROI', 'R_V1_ROI', 'R_a24_ROI', 'R_a24pr_ROI', 'R_d32_ROI', 'R_p24_ROI', 'R_p24pr_ROI', 'R_pOFC_ROI', 'R_s32_ROI', 'THALAMUS_LEFT', 'THALAMUS_RIGHT'],
[],
['L_AVI_ROI', 'L_PI_ROI', 'R_AVI_ROI', 'R_PI_ROI'],
['L_46_ROI', 'L_9-46d_ROI', 'R_46_ROI', 'R_9-46d_ROI'],
['L_OFC_ROI', 'L_pOFC_ROI', 'R_OFC_ROI', 'R_pOFC_ROI'],
    ]



anxiety_group_1=[['AMYGDALA_LEFT', 'AMYGDALA_RIGHT'],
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

anxiety_group_2=[['L_10r_ROI', 'R_10r_ROI', 'L_9a_ROI', 'R_9a_ROI', 'L_8BM_ROI', 'R_8BM_ROI'],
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
['AMYGDALA_LEFT', 'AMYGDALA_RIGHT', 'HIPPOCAMPUS_LEFT', 'HIPPOCAMPUS_RIGHT', 'ACCUMBENS_LEFT', 'ACCUMBENS_RIGHT']
]

ocd_group_1=[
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

ocd_group_2=[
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




print(data['rsFC_array_n7844'].shape)

for group_1_region, group_2_region in zip(group_1, group_2):
    if len(group_1_region) == 0 or len(group_2_region) == 0:
        print('N/A')
        continue


    # find the indices of the regions in the concept according to region_names
    indices_1= [region_names.index(region) for region in group_1_region if region in region_names]
    indices_2= [region_names.index(region) for region in group_2_region if region in region_names]
    #print(indices)
    #print(len(indices_1), len(indices_2))

    # extract the values from the data such that the first dimension is the indices_1 and the second dimension is the indices_2
    values_1=data['rsFC_array_n7844'][indices_1, :, : ][:, indices_2, :]

    #if
    values_2=data['rsFC_array_n7844'][indices_2, :, : ][:, indices_1, :]


    #threshold = 0.6
    sample=data['rsFC_array_n7844'][np.array(indices_1+indices_2), :, : ][:, np.array(indices_1+indices_2), :]

    # set nan values to 0
    sample = np.nan_to_num(sample, nan=0.0)
    values_1= np.nan_to_num(values_1, nan=0.0)
    values_2= np.nan_to_num(values_2, nan=0.0)

    adj_matrix = np.abs(sample)

    # set
    adj_matrix[list(range(len(indices_1))), :, : ][:, list(range(len(indices_1), len(indices_1+indices_2))), :] = 0
    adj_matrix[list(range(len(indices_1), len(indices_1+indices_2))), :, : ][:, list(range(len(indices_1))), :]= 0

    #print(adj_matrix[:,:,0])



    #set values within indices_1 to 0
    #for i in range(len(indices_1)):
    #   adj_matrix[list(range(len(indices_1))), list(range(len(indices_1))), :] = 0
    #    adj_matrix[list(range(len(indices_1))), list(range(len(indices_1))), :] = 0

    # Create graph
    #G = nx.from_numpy_array(np.mean(adj_matrix, axis=2))
    #pos = nx.spring_layout(G, seed=42)
#
    #plt.figure(figsize=(10, 10))
#
    ## remove self-loops
    #G.remove_edges_from(nx.selfloop_edges(G))
#
    #nx.draw_networkx_nodes(G, pos, node_size=20)
    #nx.draw_networkx_edges(G, pos, alpha=0.4)
    #plt.title("Functional Connectivity Graph (Threshold > 0.6)")
    #plt.axis('off')
#
    ##sve
    #plt.savefig("functional_connectivity_graph.png", dpi=300)
    #plt.show()


    # remove self-loops
    #for j in range(len(indices)):
    #    values[j, j, :] = 0

    #print(values.shape)

    # average


    avg= (np.mean(values_1[:,:,anx_indices_153])+np.mean(values_2[:,:,anx_indices_153]))/2

    print(avg)


print(anx_indices_153[0])
print(data['subject_list_n7844_ge600s'][anx_indices_153[0]])

print(healthy_indices_153[1])
print(data['subject_list_n7844_ge600s'][healthy_indices_153[1]])

print(1/0)

# implement a 2-layer GCN
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data

class GCN(nn.Module):
    # GCN model with two layers using adjacency matrix as input
    def __init__(self, num_features):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(num_features, 16)
        self.conv2 = GCNConv(16, 2)

    def forward(self, x, adj):
        # Convert adjacency matrix to edge index format
        edge_index = adj.nonzero().t().contiguous()
        edge_weight= adj[edge_index[0], edge_index[1]]

        x = self.conv1(x, edge_index, edge_weight=edge_weight)
        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        x = self.conv2(x, edge_index, edge_weight=edge_weight)
        return F.log_softmax(x, dim=1)


model = GCN(num_features=10)
optimizer = optim.Adam(model.parameters(), lr=0.01)


for index in anx_indices_153:
    # create a graph for each index
    # create a node feature matrix with shape (num_nodes, num_features)
    num_nodes = len(indices_1) + len(indices_2)
    x = torch.randn(num_nodes, 10)
    # create an adjacency matrix with shape (num_nodes, num_nodes)
    adj = torch.tensor(adj_matrix[:, :, index], dtype=torch.float)

    # create a PyTorch Geometric Data object
    data = Data(x=x, edge_index=adj.nonzero().t().contiguous(),
                edge_attr=adj[adj.nonzero().t().contiguous()[:, 0], adj.nonzero().t().contiguous()[:, 1]])
    # forward pass
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    # compute loss (dummy target for illustration)
    target = torch.randint(0, 2, (num_nodes,))
    loss = F.nll_loss(out, target)
    # backward pass and optimization
    loss.backward()
    optimizer.step()

print("Training complete.")
