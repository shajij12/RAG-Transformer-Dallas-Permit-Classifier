import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler

from capstone.config import (
    NUMERIC_FEATURES,
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    COST_LABELS,
    RANDOM_STATE,
    results_dir,
    models_dir,
)

# Cost class label to integer mapping
# Very Low=0, Low=1, Medium=2, High=3, Very High=4

COST_CLASS_MAP = {label: idx for idx, label in enumerate(COST_LABELS)}

def encode_categorical(df_train, df_val=None, df_test=None, top_n=50, strategy='other'):
    """Label encode categorical features for Transformer embedding input.
    
    strategy='other'         : Rare/unseen categories → 'OTHER' (Strategy 1)
    strategy='most_frequent' : Rare/unseen categories → most frequent training category (Strategy 2)
    """
    df_train = df_train.copy()
    df_val   = df_val.copy()  if df_val  is not None else None
    df_test  = df_test.copy() if df_test is not None else None

    top_categories = {}
    most_frequent  = {}

    for col in CATEGORICAL_FEATURES:
        if col not in df_train.columns:
            continue

        vc = df_train[col].astype(str).value_counts()
        top_cats = vc.nlargest(top_n).index
        top_categories[col] = set(top_cats)
        most_frequent[col]  = vc.index[0]  # single most frequent in training

        if strategy == 'other':
            fallback = 'OTHER'
        else:
            fallback = most_frequent[col]

        # Bucket rare training categories → fallback
        df_train[col] = df_train[col].astype(str).where(
            df_train[col].astype(str).isin(top_cats), other=fallback
        )
        # Force fallback into training so LabelEncoder always knows it
        if fallback not in df_train[col].values:
            df_train.loc[df_train.index[0], col] = fallback

        if df_val is not None and col in df_val.columns:
            df_val[col] = df_val[col].astype(str).where(
                df_val[col].astype(str).isin(top_cats), other=fallback
            )
        if df_test is not None and col in df_test.columns:
            df_test[col] = df_test[col].astype(str).where(
                df_test[col].astype(str).isin(top_cats), other=fallback
            )

    label_encoders = {
        col: LabelEncoder().fit(df_train[col].astype(str))
        for col in CATEGORICAL_FEATURES
        if col in df_train.columns
    }

    for col, le in label_encoders.items():
        df_train[col] = le.transform(df_train[col].astype(str))
        if df_val is not None and col in df_val.columns:
            df_val[col] = le.transform(df_val[col].astype(str))
        if df_test is not None and col in df_test.columns:
            df_test[col] = le.transform(df_test[col].astype(str))

    print(f"Categorical features encoded: {list(label_encoders.keys())}")
    print(f"Strategy: '{strategy}' — top-{top_n} bucketing applied")
    return df_train, df_val, df_test, label_encoders, top_categories


def encode_target(df_train, df_val=None, df_test=None):
    """Encode COST_CLASS labels to integers for classification.

    Very Low=0, Low=1, Medium=2, High=3, Very High=4

    Parameters
    ----------
    df_train : pd.DataFrame
        Training set with COST_CLASS column.
    df_test : pd.DataFrame or None
        Test set with COST_CLASS column.

    Returns
    -------
    y_train : np.ndarray
        Integer encoded target for training set.
    y_test : np.ndarray or None
        Integer encoded target for test set.
    """
    y_train = df_train['COST_CLASS'].map(COST_CLASS_MAP).values
    y_val   = df_val['COST_CLASS'].map(COST_CLASS_MAP).values \
              if df_val  is not None else None
    y_test  = df_test['COST_CLASS'].map(COST_CLASS_MAP).values \
              if df_test is not None else None

    print(f"Target encoded: {COST_CLASS_MAP}")
    return y_train, y_val, y_test

def scale_numeric(df_train, df_val=None, df_test=None):
    """Standardize numeric features to zero mean and unit variance.

    Fits StandardScaler on training data only and applies to both
    train and test sets to prevent data leakage.

    Parameters
    ----------
    df_train : pd.DataFrame
        Training set with numeric features.
    df_test : pd.DataFrame or None
        Test set. Transformed using train-fitted scaler.

    Returns
    -------
    df_train : pd.DataFrame
        Training set with numeric features standardized.
    df_test : pd.DataFrame or None
        Test set with numeric features standardized.
    scaler : fitted StandardScaler
        Reuse at inference time.
    """
    df_train = df_train.copy()
    df_val   = df_val.copy()  if df_val  is not None else None
    df_test  = df_test.copy() if df_test is not None else None

    num_cols = [c for c in NUMERIC_FEATURES if c in df_train.columns]

    scaler = StandardScaler()

    if len(num_cols) == 0:
        # No numeric features — return unchanged with a dummy scaler
        return df_train, df_val, df_test, scaler

    df_train[num_cols] = scaler.fit_transform(df_train[num_cols])

    if df_val is not None:
        df_val[num_cols] = scaler.transform(df_val[num_cols])

    if df_test is not None:
        df_test[num_cols] = scaler.transform(df_test[num_cols])

    print(f"Numeric features scaled: {num_cols}")
    return df_train, df_val, df_test, scaler

def prepare_tensors(df_train, df_val, df_test, y_train, y_val, y_test):
    """Convert encoded DataFrames to PyTorch tensors for Transformer input.

    Parameters
    ----------
    df_train : pd.DataFrame
        Encoded and scaled training set.
    df_val : pd.DataFrame
        Encoded and scaled validation set.
    df_test : pd.DataFrame
        Encoded and scaled test set.
    y_train : np.ndarray
        Encoded training target.
    y_val : np.ndarray
        Encoded validation target.
    y_test : np.ndarray
        Encoded test target.

    Returns
    -------
    Tuple of 9 tensors:
        X_cat_train, X_num_train, y_train_t
        X_cat_val,   X_num_val,   y_val_t
        X_cat_test,  X_num_test,  y_test_t
    """
    cat_cols     = [c for c in CATEGORICAL_FEATURES if c in df_train.columns]
    num_cols     = [c for c in NUMERIC_FEATURES     if c in df_train.columns]
    bin_cols     = [c for c in BINARY_FEATURES      if c in df_train.columns]
    all_num_cols = num_cols + bin_cols

    # training tensors
    X_cat_train = torch.tensor(df_train[cat_cols].values,     dtype=torch.long)
    X_num_train = torch.tensor(df_train[all_num_cols].values, dtype=torch.float32)
    y_train_t   = torch.tensor(y_train,                       dtype=torch.long)

    # validation tensors
    X_cat_val   = torch.tensor(df_val[cat_cols].values,       dtype=torch.long)
    X_num_val   = torch.tensor(df_val[all_num_cols].values,   dtype=torch.float32)
    y_val_t     = torch.tensor(y_val,                         dtype=torch.long)

    # test tensors
    X_cat_test  = torch.tensor(df_test[cat_cols].values,      dtype=torch.long)
    X_num_test  = torch.tensor(df_test[all_num_cols].values,  dtype=torch.float32)
    y_test_t    = torch.tensor(y_test,                        dtype=torch.long)

    print(f"Train      — categorical: {X_cat_train.shape}, numeric: {X_num_train.shape}")
    print(f"Validation — categorical: {X_cat_val.shape},   numeric: {X_num_val.shape}")
    print(f"Test       — categorical: {X_cat_test.shape},  numeric: {X_num_test.shape}")

    return (X_cat_train, X_num_train, y_train_t, X_cat_val,   X_num_val,   y_val_t, X_cat_test,  X_num_test,  y_test_t)