
import pickle as pkl
import random

import numpy as np
from numpy.ma.core import indices

import matplotlib.pyplot as plt
import networkx as nx

# disable warnings
import warnings
warnings.filterwarnings("ignore")




def load_r_data():
    import rpy2.robjects as robjects
    from rpy2.robjects import r, globalenv

    #robjects.r['load']('./data/rsFC_03mm_glasser_379x379xn7844.RData') fc_run1.RData
    robjects.r['load']('./data/fc_run1.RData')
    # List all loaded variable names
    var_names = robjects.r['ls']()
    print("Loaded variables:", var_names)

    # Convert into Python dict of NumPy arrays
    fc_run = globalenv["fc_run_1"]

    fc_dict = {}
    for n in fc_run.names:
        element = fc_run.rx2(n)  # access by name
        fc_dict[str(n)] = np.array(element)

    # Save into a pickle
    with open("./data/fc_run1_list.pkl", "wb") as f:
        pkl.dump(fc_dict, f)



def load_label():
    import pandas as pd

    # read the txt file, tab-separated
    df = pd.read_csv("./data/cbcl01.txt", sep="\t", header=None)

    # save as csv
    df.to_csv("./data/fc_run1_label.csv", index=False)



def read_label():
    import pickle as pkl
    import pandas as pd

    # Load your dict
    with open("./data/fc_run1_list.pkl", "rb") as f:
        data_dict = pkl.load(f)

    # Load the CSV file
    df = pd.read_csv("./data/fc_run1_label.csv")

    # Make sure column indexing matches (Python is 0-based index, column 4 = index 3)
    id_column = df.columns[4]  # the 4th column

    label_column = df.columns[182] #conduct  #  df.columns[146]  #attention  # df.columns[164] # ODD    # df.columns[138] #"Anxious Depressed Raw Score"

    # Create a lookup dictionary for quick ID -> label
    id_to_label = dict(zip(df[id_column], df[label_column]))

    #print(id_to_label)

    # Add label values into your dict
    for key in data_dict.keys():
        if key in id_to_label:
            data_dict[key] = {
                "data": data_dict[key],
                "label": id_to_label[key]
            }
        else:
            data_dict[key] = {
                "data": data_dict[key],
                "label": None  # or np.nan if you prefer
            }




    print(data_dict)
    # Save the updated dict back
    with open("fc_run1_with_labels_cond.pkl", "wb") as f:
        pkl.dump(data_dict, f)


read_label()