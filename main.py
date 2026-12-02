import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from BO import run_BO
from NeuralNetwork import train, get_data


class My_HypOpt(nn.Module):
    def __init__(self, hyppar, ref_point):
        super().__init__()
        self.hyppar = [*hyppar.keys()]
        self.idx = 0
        self.register_buffer('dim', torch.tensor([len(self.hyppar)]))
        self.register_buffer('num_objectives', torch.tensor([19]))
        self.register_buffer('ref_point', ref_point)
        self.init_bounds(hyppar)
        self.read_data()

    def init_bounds(self, hyppar):
        bounds = torch.empty((2, self.dim)).float()
        for i, (low, up) in enumerate(hyppar.values()):
            bounds[0, i] = low
            bounds[1, i] = up
        self.register_buffer('bounds', bounds)

    def read_data(self):
        self._smiles = pd.read_csv("./smiles.csv")
        self._solubilities = pd.read_csv("./solubilities.csv")

    def forward(self, x, iteration):
        results = []
        for i in range(x.shape[0]):
            hp_values = x[i]
            config = {**dict(zip(self.hyppar, hp_values))}
            config["radius"] = int(config["radius"])
            config["bits"] = int(2 ** int(config["bits"]))
            config["hidden_layers"] = int(config["hidden_layers"])
            config["nodes"] = int(2 ** int(config["nodes"]))
            #    config["epochs"] = int(config["epochs"])      # UNCOMMENT
            config["epochs"] = 500  # COMMENT OR DELETE
            config["learning_rate"] = 10 ** config["learning_rate"]
            config["reduction"] = float(config["reduction"])
            config["dropout"] = float(10 ** (config["dropout"]))
            config["BATCH_DIM"] = int(2 ** int(config["BATCH_DIM"]))
            config["Num_features"] = int(config["Num_features"])
            r2 = torch.tensor(train(config, self._smiles, self._solubilities, self.idx, prefix=str(iteration)+'.'+str(i)))
            results.append(r2)
            self.idx += 1
        return torch.stack(results, dim=0)


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--time_lim', type=float, default=10)
    args = parser.parse_args()

    HYPPAR = {
        "radius": (1, 4),
        "bits": (8, 13),
        "hidden_layers": (1, 5),
        "nodes": (5, 14),
        "learning_rate": (-4.2, -1.8),
        "reduction": (0.2, 1.0),
        "dropout": (-2, -.3),
        "BATCH_DIM": (7, 11),
        "Num_features": (0, 18),
        #     "epochs": (100, 500)  # UNCOMMENT
    }

    REF_POINT = torch.tensor([0.51, 0.33, 0.52, 0.32, 0.42, 0.2, 0.82, 0.89, 0.87, 0.89, 0.89, 0.83, 0.85, 0.89, 0.81, 0.81, 0.81, 0.81, 0.81])
#    REF_POINT = torch.tensor([0.15]*15)
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    EPOCHS = 100  # number of bayesian optimization cycles
    MC_SAMPLES = 1

    TIME_LIM = int(args.time_lim * 60.)

    problem = My_HypOpt(HYPPAR, REF_POINT).to(DEVICE).double()
    res = run_BO(
                problem,
                results_path = './results/',
                epochs = EPOCHS, 
                mc_samples = MC_SAMPLES,
                time_lim = TIME_LIM,
                initial_data_path = None)#'./BO_results_data.npy') ## if from scratch then set 'initial_data_path = None'

    #print(f"hvs : {res['hvs']}")

    for k in ['data', 'pareto_mask']:
        np.save('BO_results_' + k + '.npy', res[k])
