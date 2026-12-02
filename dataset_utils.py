import numpy as np
import pandas as pd


def balanced_split(df_out: pd.DataFrame, train_frac: float):
    '''
    not super-precise
    only for small datasets (it is sequential, I wouldn't use it for a dataset larger than 100'000)
    not deterministic (good :) )
    '''
    df = df_out.copy(deep=True)
    train_set = []

    nan_count = df.notna().sum(axis=0).to_numpy()
    col_probs = 1 / nan_count
    col_target = train_frac * nan_count
    t_count = np.zeros(df.shape[1])

    target_size = int(df_out.shape[0] * train_frac)
    print('Preparing dataset...')
    while len(train_set) < target_size:
        #if len(train_set) % 1000 == 0:
            #print(f"{len(train_set)}/{target_size} done.")

        col_weights = (col_target - t_count) / col_target
        col_weights = col_weights.clip(min=0)

        probs = np.zeros(df.shape[0]) + 0.0001
        for j in range(df.shape[1]):
            probs[df.iloc[:, j].notna()] += col_probs[j] * col_weights[j]

        for j in range(df.shape[1]):
            if col_weights[j] == 0:
                probs[df.iloc[:, j].notna()] = 0

        if probs.sum() == 0:
            return train_set, df.index.values
        probs = probs / probs.sum()

        indices = df.index.values
        new_entry = np.random.choice(indices, replace=False, p=probs)

        count = df.loc[new_entry].notna().to_numpy().astype(int)
        t_count += count

        train_set.append(new_entry)
        df.drop(new_entry, inplace=True)
    print('Dataset ready')
    return train_set, df.index.values
    
def split_array(arr, N):
    step = int(len(arr)/N)
    arr_list = []
    curr_idx = 0
    for _ in range(N-1):
        arr_list.append(arr[curr_idx:curr_idx+step])
        curr_idx += step
    arr_list.append(arr[curr_idx:])
    return arr_list



def balanced_cross_val(df_out: pd.DataFrame, n_folds: int):
    data = df_out.to_numpy()
    mask_real = ~np.isnan(data)
    notnan = (mask_real).sum(axis=0)
    cols_sorted_sparsity = [col for _, col in sorted(zip(notnan, np.arange(len(notnan))))]
    folds = {i: [] for i in range(n_folds)}
    used_idx = set()
    for col in cols_sorted_sparsity:
        indices = np.random.permutation([idx for idx, cond in enumerate(mask_real[:, col]) if (cond and idx not in used_idx)])
        used_idx.update(indices)
        indices_list = split_array(indices, n_folds)
        for fold, split in enumerate(indices_list):
            folds[fold].extend(split)
        # mask = [i not in indices for i in range(len(data))]
    for i in range(n_folds):
        test_idx = np.array(folds[i])
        train_idx_list = [folds[j] for j in range(n_folds) if j!=i]
        train_idx = np.concatenate(train_idx_list, axis=0)
        yield train_idx, test_idx

