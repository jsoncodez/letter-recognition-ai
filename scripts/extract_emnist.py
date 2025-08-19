from model.preprocess import load_emnist_data, preprocess_data


data_dir = 'data/emnist/'


X, y = load_emnist_data(data_dir)

X_train, X_val, y_train, y_val = preprocess_data(X, y)


print(f"Training data shape: {X_train.shape}")
print(f"Validation data shape: {X_val.shape}")
