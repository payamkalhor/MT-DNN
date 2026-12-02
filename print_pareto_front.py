import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data = np.load("BO_results_data.npy")
mask = np.load("BO_results_pareto_mask.npy")

dataset_names = ["ethanol",
                 "Reaxys_ethanol",
                 "benzene",
                 "Reaxys_benzene",
                 "acetone",
                 "Reaxys_acetone",
                 "methanol",
                 "acetonitrile",
                 "ethylacetate",
                 "water",
                 "phys",
                 "ochem",
                 "delaney",
                 "curated",
                 "AqeousSolu",
                 "aqua"]
additional_props = ["mp",
                    "logp",
                    "freesolv"]
columns_here = ['radius', 'bits', 'hidden_layers', 'nodes', 'learning_rate', 'reduction', 'dropout', 'BATCH_DIM', 'Num_features']+[x+"_R2_valid" for x in dataset_names]+[x+"_R2_valid" for x in additional_props]

pareto = data[mask][:, -19:]
idx = np.array([i for i in range(len(mask)) if mask[i]])
data = data[idx]
df = pd.DataFrame(data, columns=columns_here, index=idx)

df["radius"] = df["radius"].astype(int)
df["bits"] = 2**df["bits"].astype(int)
df["hidden_layers"] = df["hidden_layers"].astype(int)
df["nodes"] = 2**df["nodes"].astype(int)    
df["learning_rate"] = 10**df["learning_rate"]
df["reduction"] = df["reduction"].astype(float)
df["dropout"] = 10**df["dropout"]
df["BATCH_DIM"] = 2**df["BATCH_DIM"].astype(int)
df["Num_features"] = df["Num_features"].astype(int)

# test
for i in df.index.values:
    data = np.load('./test_mean_iteration' + str(i) + '.npy')
    r2, mse = data[0], data[1]
    columns_here = [x+"_mse_test" for x in dataset_names] + [x+"_mse_test" for x in additional_props]
    df.loc[i, columns_here] = mse
    columns_here = [x+"_R2_test" for x in dataset_names] + [x+"_R2_test" for x in additional_props]
    df.loc[i, columns_here] = r2
for i in df.index.values:
    data = np.load('./test_std_iteration' + str(i) + '.npy')
    r2, mse = data[0], data[1]    
    columns_here = [x+"_mse_std_test" for x in dataset_names] + [x+"_mse_std_test" for x in additional_props]
    df.loc[i, columns_here] = mse
    columns_here = [x+"_R2_std_test" for x in dataset_names] + [x+"_R2_std_test" for x in additional_props]
    df.loc[i, columns_here] = r2

# valid
for i in df.index.values:
    data = np.load('./valid_mean_iteration' + str(i) + '.npy')
    r2, mse = data[0], data[1]
    columns_here = [x+"_mse_valid" for x in dataset_names] + [x+"_mse_valid" for x in additional_props]
    df.loc[i, columns_here] = mse
    columns_here = [x+"_R2_valid" for x in dataset_names] + [x+"_R2_valid" for x in additional_props]
    df.loc[i, columns_here] = r2
for i in df.index.values:
    data = np.load('./valid_std_iteration' + str(i) + '.npy')
    r2, mse = data[0], data[1]    
    columns_here = [x+"_mse_std_valid" for x in dataset_names] + [x+"_mse_std_valid" for x in additional_props]
    df.loc[i, columns_here] = mse
    columns_here = [x+"_R2_std_valid" for x in dataset_names] + [x+"_R2_std_valid" for x in additional_props]
    df.loc[i, columns_here] = r2

# train
for i in df.index.values:
    data = np.load('./train_mean_iteration' + str(i) + '.npy')
    r2, mse = data[0], data[1]
    columns_here = [x+"_mse_train" for x in dataset_names] + [x+"_mse_train" for x in additional_props]
    df.loc[i, columns_here] = mse
    columns_here = [x+"_R2_train" for x in dataset_names] + [x+"_R2_train" for x in additional_props]
    df.loc[i, columns_here] = r2
for i in df.index.values:
    data = np.load('./train_std_iteration' + str(i) + '.npy')
    r2, mse = data[0], data[1]    
    columns_here = [x+"_mse_std_train" for x in dataset_names] + [x+"_mse_std_train" for x in additional_props]
    df.loc[i, columns_here] = mse
    columns_here = [x+"_R2_std_train" for x in dataset_names] + [x+"_R2_std_train" for x in additional_props]
    df.loc[i, columns_here] = r2
    
df.round(4).to_csv('ParetoFront.csv') 

import csv

def select_highest_values(input_file, output_file, selected_columns):
    with open(input_file, 'r') as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    highest_values = {}

    for column in selected_columns:
        highest_value = None

        for row in rows:
            value = float(row[column])

            if highest_value is None or value > highest_value:
                highest_value = value
                highest_values[column] = row

    with open(output_file, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Column'] + reader.fieldnames)  # Write the header

        for column in selected_columns:
            row = highest_values[column]
            writer.writerow([column] + list(row.values()))

# Example usage
input_file = 'ParetoFront.csv'  # Replace with your input file name
output_file = 'ParetoFront_selected.csv'  # Replace with your output file name
selected_columns = ["ethanol_R2_valid",
                 "Reaxys_ethanol_R2_valid",
                 "benzene_R2_valid",
                 "Reaxys_benzene_R2_valid",
                 "acetone_R2_valid",
                 "Reaxys_acetone_R2_valid",
                 "methanol_R2_valid",
                 "acetonitrile_R2_valid",
                 "ethylacetate_R2_valid",
                 "water_R2_valid",
                 "phys_R2_valid",
                 "ochem_R2_valid",
                 "delaney_R2_valid",
                 "curated_R2_valid",
                 "AqeousSolu_R2_valid",
                 "aqua_R2_valid",
                 "mp_R2_valid",
                 "logp_R2_valid",
                 "freesolv_R2_valid"]  # Replace with your selected column names

select_highest_values(input_file, output_file, selected_columns)



