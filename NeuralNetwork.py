import gc
import os
import pickle
from multiprocessing import Pool
import numpy as np
import pandas as pd
import tensorflow as tf
from matplotlib import pyplot as plt
from rdkit import RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem import MolFromSmiles as smi2mol
from tensorflow import keras
from tensorflow.keras import backend as K
from tensorflow.keras import layers
from dataset_utils import balanced_split
from dataset_utils import balanced_cross_val
RDLogger.DisableLog('rdApp.*')
np.set_printoptions(precision=3, suppress=True)

def r2_masked(y_true, y_pred):
    mask = K.cast(K.not_equal(y_true, -200), K.floatx())
    ss_res = K.sum(K.square(y_true * mask - y_pred * mask))
    ss_tot = K.sum(K.square((y_true * mask - K.sum(y_true * mask) / K.sum(mask)) * mask))
    return 1 - ss_res / (ss_tot + K.epsilon())
def r2_masked_eval(y_true, y_pred):
    mask = (y_true != -200).astype(bool)
    ss_res = np.square(y_true[mask] - y_pred[mask]).sum()
    ss_tot = np.sum(np.square((y_true[mask] - np.sum(y_true[mask]) / np.sum(mask))))
    return 1 - ss_res / (ss_tot + 0.0001)
def MSE_masked(y_true, y_pred):
    mask = K.cast(K.not_equal(y_true, -200), K.floatx())
    mse = K.sum(K.square(y_true * mask - y_pred * mask)) / K.sum(mask)
    return mse
def MSE_masked_eval(y_true, y_pred):
    mask = (y_true != -200).astype(bool)
    mse = np.square(y_true[mask] - y_pred[mask]).sum() / np.sum(mask)
    return mse
def build_and_compile_model(config):
    layer_list = []
    for i in range(config['hidden_layers']):
        num_nodes = int(round(config["nodes"] * config["reduction"] ** (i)))
        if num_nodes < 16:
            num_nodes = 16
        layer_list.extend([
            layers.Dense(num_nodes, activation='relu'),
            layers.Dropout(config["dropout"], input_shape=(config["BATCH_DIM"], num_nodes))
        ])
    model = keras.Sequential([
        *layer_list,
        layers.Dense(19)])
    loss = MSE_masked
    model.compile(loss=loss, optimizer=tf.keras.optimizers.Adam(config['learning_rate']), metrics=[r2_masked])
    return model
def plot_loss(history, idx):
    plt.plot(history.history['loss'], label='train_loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.ylim([0, 1.2])
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('loss_' + str(idx) + '.png')
    plt.close()
def plot_r2_masked(history, idx):
    plt.plot(history.history['r2_masked'], label='train_r2_masked')
    plt.plot(history.history['val_r2_masked'], label='val_r2_masked')
    plt.ylim([0, 1])
    plt.xlabel('Epoch')
    plt.ylabel('r2')
    plt.legend()
    plt.grid(True)
    plt.savefig('r2_' + str(idx) + '.png')
    plt.close()
def evaluate(dnn_model, test_features, Normalized_test_labels):
    preds = dnn_model.predict(test_features)
    r2 = []
    MSE = []
    for i in range(preds.shape[-1]):
        r2.append(r2_masked_eval(Normalized_test_labels[:, i], preds[:, i]))
        MSE.append(MSE_masked_eval(Normalized_test_labels[:, i], preds[:, i]))
    return np.array(r2), np.array(MSE)
def smiles_to_fingerprint(smiles, radius, bits):
    m1 = smi2mol(smiles)
    fp = AllChem.GetMorganFingerprintAsBitVect(m1, radius, nBits=bits)
    return np.array(fp)
def get_data(smiles, config, solubilities):
    args = [(s[0], config["radius"], config["bits"]) for s in smiles.values]
    with Pool(os.cpu_count() - 2) as p:
        fingerprints = p.starmap(smiles_to_fingerprint, args)
    fp = pd.DataFrame(fingerprints)
    #  pearson_r2 = features.corr(method='pearson')
    Normalized_features = pd.read_csv("./Normalized_features.csv")
    df = pd.concat([fp, Normalized_features, solubilities], axis=1)
    train_idx, test_idx = balanced_split(solubilities, train_frac=0.8)
    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]


#    train_df = df.sample(frac=0.8, random_state=42)
#    test_df = df.drop(train_df.index)
    train_df2 = train_df.copy()
    test_df2 = test_df.copy()
    train_features = train_df2.iloc[:, :config["bits"] + config["Num_features"]]
    test_features = test_df2.iloc[:, :config["bits"] + config["Num_features"]]
    train_labels = train_df2.iloc[:, -19:]
    test_labels = test_df2.iloc[:, -19:]
    test_df_labels = test_df2.iloc[:, -19:].values.tolist()
    std_test = []
    std_train = []
    std_valid = []
    std_test_labels = np.std(test_labels) ** 2
    std_test.append(std_test_labels)
    np.savetxt('std_test' + '.txt', std_test)

    train_std_1 = train_labels.sample(frac=0.8, random_state=42)
    valid_std_1 = train_labels.drop(train_std_1.index)
    train_std_2 = np.std(train_std_1) ** 2
    valid_std_2 = np.std(valid_std_1) ** 2
    std_train.append(train_std_2)
    std_valid.append(valid_std_2)
    std_train_mean = np.mean(std_train, axis=0)
    std_valid_mean = np.mean(std_valid, axis=0)
    np.savetxt('squared_std_train' + '.txt', std_train_mean)
    np.savetxt('squared_std_valid' + '.txt', std_valid_mean)

    mask_train = ~np.isnan(train_labels.to_numpy())
    train_l = train_labels.to_numpy()
    means, stds = [], []
    for i in range(mask_train.shape[1]):
        mask = mask_train[:, i].squeeze()
        column = train_l[:, i].squeeze()[mask]
        means.append(column.mean())
        stds.append(column.std())

    Normalized_train_labels = (train_l - np.asarray(means)) / np.asarray(stds)
    Normalized_test_labels = (test_labels.to_numpy() - np.asarray(means)) / np.asarray(stds)
    Normalized_train_labels[np.isnan(Normalized_train_labels)] = -200
    Normalized_test_labels[np.isnan(Normalized_test_labels)] = -200

    train_x, train_y = train_features.values, Normalized_train_labels
    test_x, test_y = test_features.values, Normalized_test_labels

    return train_x, train_y, test_x, test_y, test_df_labels, test_idx
def train(config, smiles: pd.DataFrame, solubilities: pd.DataFrame, idx: int, verbose=False, prefix: str = ''):
    train_x, train_y, test_x, test_y, test_df_labels, test_idx = get_data(smiles, config, solubilities)
    from sklearn.model_selection import KFold    
    indices = np.arange(len(train_x))
    results_train = []
    results_valid = []
    results_test = []
    
 #   kf = KFold(n_splits=5)
#    for fold in range(3):
    for fold, (train_idx, valid_idx) in enumerate(balanced_cross_val(pd.DataFrame(train_y), n_folds = 3)):
        print("train_idx", train_idx.shape)
        print("valid_idx", valid_idx.shape)
        train_x_new = train_x[train_idx]
        train_y_new = train_y[train_idx]
        valid_x_new = train_x[valid_idx]
        valid_y_new = train_y[valid_idx]
        # For std only
#        train_y_new_for_std = pd.DataFrame(train_y_new)
#        valid_y_new_for_std = pd.DataFrame(valid_y_new)
        
#        std_train_labels_squared = np.std(train_y_new_for_std) ** 2
#        std_train.append(std_train_labels_squared)
#        std_valid_labels_squared = np.std(valid_y_new_for_std) ** 2
#        std_valid.append(std_valid_labels_squared)
    
        print('fitting model ...')
        dnn_model = build_and_compile_model(config)
        callback = tf.keras.callbacks.EarlyStopping(monitor='loss', patience=5)
        history = dnn_model.fit(
            train_x_new, train_y_new,
            validation_data = (valid_x_new, valid_y_new), 
            epochs=config["epochs"],
            batch_size=config["BATCH_DIM"],
            callbacks=[callback],
            verbose=verbose)
        print('plotting ...')
        plot_loss(history, idx)
        plot_r2_masked(history, idx)
        print('evaluating ...')
        res_train = evaluate(dnn_model, train_x_new, train_y_new)
        results_train.append(res_train)
        res_valid = evaluate(dnn_model, valid_x_new, valid_y_new)
        results_valid.append(res_valid)
        res_test = evaluate(dnn_model, test_x, test_y)
        results_test.append(res_test)

        for i in range(test_y.shape[1]):
            
            #train
            train_preds_column = dnn_model.predict(train_x_new)[:, i]
            train_results_df = pd.DataFrame({
                'SMILES': smiles.iloc[train_idx, 0],
              #  **{'Original_Data_' + str(j + 1): col for j, col in enumerate(zip(*train_df_labels))},
                'True_Labels': train_y_new[:, i],
                'Predicted_Labels': train_preds_column
            })
            train_results_df.to_csv(f'iter{prefix}_train_fold_{fold + 1}_label_{i + 1}.csv', index=False)
            #test
            test_preds_column = dnn_model.predict(test_x)[:, i]
            test_results_df = pd.DataFrame({
                'SMILES': smiles.iloc[test_idx, 0],
                **{'Original_Data_' + str(j + 1): col for j, col in enumerate(zip(*test_df_labels))},
                'True_Labels': test_y[:, i],
                'Predicted_Labels': test_preds_column
            })
            test_results_df.to_csv(f'iter{prefix}_test_fold_{fold + 1}_label_{i + 1}.csv', index=False)
            
            # validation
            valid_preds_column = dnn_model.predict(valid_x_new)[:, i]
            valid_results_df = pd.DataFrame({
                'True_Labels': valid_y_new[:, i],
                'Predicted_Labels': valid_preds_column
            })
            valid_results_df.to_csv(f'iter{prefix}_valid_fold_{fold + 1}_label_{i + 1}.csv', index=False)
            

    results_train_mean = np.mean(results_train, axis=0)
    results_valid_mean = np.mean(results_valid, axis=0)
    results_test_mean = np.mean(results_test, axis=0)
    results_train_std = np.std(results_train, axis=0)/np.sqrt(3)
    results_valid_std = np.std(results_valid, axis=0)/np.sqrt(3)
    results_test_std = np.std(results_test, axis=0)/np.sqrt(3)
    
#    std_train_mean = np.mean(std_train, axis=0)
#    std_valid_mean = np.mean(std_valid, axis=0)
    
    print(f'R2 on train set: {results_train_mean[0]}+-{results_train_std[0]}, MSE on train set: {results_train_mean[1]}+-{results_train_std[1]}')
    print(f'R2 on valid set: {results_valid_mean[0]}+-{results_valid_std[0]}, MSE on valid set: {results_valid_mean[1]}+-{results_valid_std[1]}')
    print(f'R2 on test set: {results_test_mean[0]}+-{results_test_std[0]}, MSE on test set: {results_test_mean[1]}+-{results_test_std[1]}')
        
    np.save('train_mean_iteration' + str(idx) + '.npy', results_train_mean)  
    np.save('train_std_iteration' + str(idx) + '.npy', results_train_std)
    np.save('valid_mean_iteration' + str(idx) + '.npy', results_valid_mean)  
    np.save('valid_std_iteration' + str(idx) + '.npy', results_valid_std)
    np.save('test_mean_iteration' + str(idx) + '.npy', results_test_mean)
    np.save('test_std_iteration' + str(idx) + '.npy', results_test_std)
#    np.savetxt('squared_std_train_mean_iteration' + str(idx) + '.txt', std_train_mean)
#    np.savetxt('squared_std_valid_mean_iteration' + str(idx) + '.txt', std_valid_mean)
    gc.collect()

    return results_valid_mean[0]

