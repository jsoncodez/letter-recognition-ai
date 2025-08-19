import numpy as np
import os
from sklearn.model_selection import train_test_split
from scipy.io import loadmat

def load_emnist_data(data_dir, split='train'):

    mat_file = os.path.join(data_dir, 'emnist-bymerge.mat')
    data = loadmat(mat_file)


    if split == 'train':
        images = data['dataset']['train'][0,0]['images'][0,0]
        labels = data['dataset']['train'][0,0]['labels'][0,0].flatten()
    elif split == 'test':
        images = data['dataset']['test'][0,0]['images'][0,0]
        labels = data['dataset']['test'][0,0]['labels'][0,0].flatten()
    else:
        raise ValueError("split must be 'train' or 'test'")

    X = images.reshape(-1, 28, 28, order='F')
    X = np.transpose(X, (0, 2, 1))
    X = np.flip(X, axis=1)
    X = X.reshape(-1, 28, 28, 1)
    X = X / 255.0


    y = labels.astype(int)

    return X, y


def preprocess_data(X, y):

    valid_idx = y < 36
    X = X[valid_idx]
    y = y[valid_idx]


    y = np.eye(36)[y]


    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    return X_train, X_val, y_train, y_val
