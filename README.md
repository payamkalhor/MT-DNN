# MT-DNN: Multi-Task Deep Neural Network for Solubility Prediction

## Overview

This repository contains the implementation of a multi-task deep neural network (MT-DNN) developed for the simultaneous prediction of molecular solubility (LogS) across multiple datasets, together with related physicochemical properties.

The model addresses 19 prediction tasks: 16 LogS datasets, lipophilicity (LogP), melting point (MP), and hydration free energy (ΔGhyd).

Molecular structures are represented using Morgan fingerprints generated from SMILES strings. These are combined with precomputed molecular features and used as input to a shared neural network architecture. Bayesian optimisation based on multi-objective expected hypervolume improvement is used to optimise the model hyperparameters across the 19 tasks.

## Repository Contents

| File | Description |
|---|---|
| `main.py` | Main script for Bayesian optimisation and model training. |
| `NeuralNetwork.py` | Defines the neural network architecture, data processing, training, and evaluation procedures. |
| `BO.py` | Implements multi-objective Bayesian optimisation (written by Luca Torresi, see Attribution). |
| `dataset_utils.py` | Provides dataset splitting and cross-validation utilities. |
| `print_pareto_front.py` | Analyses and exports the Pareto-optimal solutions. |
| `smiles.csv` | (Not stored here; available on Zenodo.) Molecular structures represented as SMILES strings. |
| `solubilities.csv` | (Not stored here; available on Zenodo.) Target values for the prediction tasks. |
| `Normalized_features.csv` | (Not stored here; available on Zenodo.) Precomputed molecular features. |

## Related repositories

This repository is part of a set of repositories accompanying the preprint
(https://doi.org/10.26434/chemrxiv.15012822/v1):

- [MT-DNN](https://github.com/payamkalhor/MT-DNN): multitask DNN with multi-objective Bayesian optimisation for the 19 tasks.
- [MT-ST-MEGAN](https://github.com/payamkalhor/MT-ST-MEGAN): multitask and single-task MEGAN model.
- [ST-GATv2](https://github.com/payamkalhor/ST-GATv2): single-task GATv2 models.
- [ST-Models](https://github.com/payamkalhor/ST-Models): single-task RF, GPR, SVR and DNN (hyperparameters taken from selected MT-DNN) baselines.
- [ST-DNN-Full](https://github.com/payamkalhor/ST-DNN-Full): single-task DNN model with the hyperparameters optimized fully with multi-objective Bayesian optimisation.

## Requirements

The implementation uses Python and the following main packages:

- NumPy
- Pandas
- TensorFlow / Keras
- PyTorch
- BoTorch
- GPyTorch
- RDKit
- scikit-learn
- Matplotlib

Compatible package versions may be required, particularly for BoTorch and GPyTorch, because their APIs have changed between releases.
The experiments were run with Python 3.10.6, TensorFlow 2.9.1, PyTorch 1.10.2, BoTorch 0.6.2,
GPyTorch 1.8.1, RDKit 2022.09.1, scikit-learn 1.1.1, NumPy 1.23.1 and pandas 2.1.4.

## Input Data

The model requires the following three input files in the working directory:

- `smiles.csv`: molecular SMILES strings.
- `solubilities.csv`: target values for the 19 prediction tasks.
- `Normalized_features.csv`: precomputed molecular descriptors/features.

The rows in all three files must correspond to the same molecules and must be in exactly the same order. The target data should contain 19 columns, corresponding to the prediction tasks. The data (16 of the 19 tasks; the three Reaxys-derived datasets cannot be redistributed) are
available on Zenodo: https://doi.org/10.5281/zenodo.24731798. The files there are named
`smiles_public.csv`, `solubilities_public.csv` and `Normalized_features_public.csv`; rename them to
`smiles.csv`, `solubilities.csv` and `Normalized_features.csv` to run the code. Because these files
have 16 task columns instead of the 19 of the study, the results obtained with them will differ from
the 19-task results reported in the preprint.

Missing target values are handled using a masking procedure in the training code.

The code is written for 19 tasks. To run it with a different number of tasks N (for example the 16
tasks of the public data), replace 19 by N in the following places:

- `NeuralNetwork.py`: the output layer `layers.Dense(19)` and the three label slices
  `iloc[:, -19:]` (`train_labels`, `test_labels` and `test_df_labels`);
- `main.py`: `num_objectives` (`torch.tensor([19])`) and the length of the reference point
  `REF_POINT`;
- `print_pareto_front.py`: the slice `data[mask][:, -19:]`.

The last N columns of `solubilities.csv` are taken as the task columns.

## Running the Code

After installing the required dependencies and placing the input files in the working directory, create the results directory:

```bash
mkdir -p results
```

Run the main script using:

```bash
python main.py --time_lim 10
```

The `--time_lim` argument specifies the Bayesian optimisation time limit in minutes. Its default value is 10 minutes.

The current implementation uses a maximum of 100 Bayesian optimisation iterations and trains candidate models for up to 500 epochs, with early stopping during training.
The optimised hyperparameters of the multitask model are listed in Table S3 of the Supporting
Information of the preprint.

## Outputs

The scripts generate several outputs, including:

- Bayesian optimisation results and Pareto-front information.
- Training, validation, and test predictions.
- Training and validation loss plots.
- Model performance metrics, including R² values.
- Saved numerical results for subsequent Pareto-front analysis.

The `print_pareto_front.py` script can be used to analyse the optimisation results and export the selected Pareto-optimal solutions. It should be run after the corresponding optimisation and training outputs have been generated:

```bash
python print_pareto_front.py
```

## Reproducibility

The current implementation does not explicitly fix all random seeds used in data splitting, model training, and Bayesian optimisation. Consequently, results may vary between independent executions.
## Attribution

`BO.py` (multi-objective Bayesian optimisation) was written by Luca Torresi (Karlsruhe Institute of
Technology) and is included here with his permission. The rest of the code was written by P. Kalhor.
## Citation

If you use this implementation in your research, please cite the associated preprint:

```bibtex
@misc{kalhor2026multitask,
  author    = {Kalhor, Payam},
  title     = {Multitask Neural Networks for Multi-Solvent Solubility Prediction: Joint Learning with Lipophilicity, Melting Point, and Hydration Free Energy},
  year      = {2026},
  publisher = {ChemRxiv},
  doi       = {10.26434/chemrxiv.15012822/v1},
  url       = {https://doi.org/10.26434/chemrxiv.15012822/v1},
  note      = {Preprint}
}
```

## License

The code written by P. Kalhor is released under the MIT License (see `LICENSE`). `BO.py` was written
by Luca Torresi and is included with his permission. The licence applies to the code only; the data
remain subject to the licences of their original sources, which are listed in the preprint.
