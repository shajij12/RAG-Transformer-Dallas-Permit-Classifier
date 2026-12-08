import pandas as pd
import numpy as np
import pyxlsb
import sys
import os
import csv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pyspark.sql import SparkSession
from pyspark.sql.functions import col

from capstone.config import (
    raw_data_path,
    PERMIT_TYPE,
    TARGET_COL,
    COST_BINS,
    COST_LABELS,
    MODEL_DROP_COLUMNS,
    NUMERIC_FEATURES,
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    RAW_NUMERIC,
    TEST_SIZE,
    VAL_SIZE,
    RANDOM_STATE,
    RAG_TEXT_COLUMNS,
)


def load_permits(path=raw_data_path):
    """
    Load the raw Building Permit .xlsb file.
    pyxlsb reads the binary Excel format, saves to CSV,
    then PySpark ingests the CSV for distributed profiling.
    Returns a pandas DataFrame with all 114,940 records.
    """
    from pyspark.sql import SparkSession

    # pyxlsb reads .xlsb (PySpark does not support binary Excel)
    rows = []
    with pyxlsb.open_workbook(str(path)) as wb:
        with wb.get_sheet(1) as sheet:
            for row in sheet.rows():
                rows.append([item.v for item in row])
    df = pd.DataFrame(rows[1:], columns=rows[0])
    print(f"pyxlsb read: {df.shape[0]:,} records")

    # Convert pandas DataFrame directly to Spark (no CSV round-trip)
    spark = SparkSession.builder \
        .appName("Dallas Permit Ingestion") \
        .master("local[*]") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    spark_df = spark.createDataFrame(df)
    print(f"PySpark ingested: {spark_df.count():,} records, {len(spark_df.columns)} columns")
    spark_df.groupBy("PERMITTYPE2LETTER").count().orderBy("count", ascending=False).show(10)

    spark.stop()
    print(f"Loaded: {df.shape[0]:,} records, {df.shape[1]} columns")
    return df

def filter_bu_permits(df):
    """
    Filter for Building (BU) permits only using PySpark.
    Returns df_bu with all BU records regardless of JOBVALUE.
    """
   
    spark = SparkSession.builder \
        .appName("Dallas Permit Filter") \
        .master("local[*]") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    spark_df = spark.createDataFrame(df)
    spark_bu = spark_df.filter(col("PERMITTYPE2LETTER") == PERMIT_TYPE)
    print(f"BU permits (PySpark): {spark_bu.count():,} records")

    df_bu = spark_bu.toPandas()
    spark.stop()
    return df_bu

def split_known_unknown(df_bu):
    """Split BU permits into records with and without a known JOBVALUE.

    Records where JOBVALUE is null, zero, or negative cannot be used
    for supervised training and are set aside as the "unknown" set.
    After training and validation, we apply the final model to this
    unknown set to generate estimated construction costs.

    Parameters
    ----------
    df_bu : pd.DataFrame
        BU-permit DataFrame returned by filter_bu_permits().

    Returns
    -------
    df_known : pd.DataFrame
        Rows with a valid (positive) JOBVALUE. Used for model
        training and evaluation. Expected shape (36134, 45).
    df_unknown : pd.DataFrame
        Rows where JOBVALUE is missing or zero. Used for final
        real-world predictions. Expected shape (5309, 45).
    """
    # Convert JOBVALUE to numeric (xlsb blank cells show as NaN)
    df_bu[TARGET_COL] = pd.to_numeric(df_bu[TARGET_COL], errors='coerce')

    # valid records must be non-null and strictly positive
    mask_known = df_bu[TARGET_COL].notna() & (df_bu[TARGET_COL] > 0)

    # split into known and unknown using the mask
    df_known   = df_bu[mask_known].reset_index(drop=True).copy()
    df_unknown = df_bu[~mask_known].reset_index(drop=True).copy()

    print(f"Known (JOBVALUE > 0): {df_known.shape[0]:,} records")
    print(f"Unknown (missing/zero JOBVALUE): {df_unknown.shape[0]:,} records")

    return df_known, df_unknown

def assign_cost_class(df_known):
    """
    Assign a cost class label to each record based on JOBVALUE.

    Bins are derived from equal-frequency (quantile) binning —
    pd.qcut(JOBVALUE, q=5) on 36,134 known BU permits — ensuring
    approximately equal class sizes (~7,200 records each) to avoid
    class imbalance during Transformer training.
    Bin edges are rounded to the nearest $100 for interpretability.

    Classes:
        Very Low  : $0      -    $2,800      (approx 7,251 records)
        Low       : $2,800  -    $10,000     (approx 7,786 records)
        Medium    : $10,000 -    $32,000     (approx 6,655 records)
        High      : $32,000 -    $112,000    (approx 7,219 records)
        Very High : $112,000+                (approx 7,223 records)

    Parameters
    ----------
    df_known : pd.DataFrame
        Records with valid JOBVALUE from split_known_unknown().

    Returns
    -------
    df_known : pd.DataFrame
        Same DataFrame with new column COST_CLASS added.
    """
    df_known = df_known.copy()
    df_known['COST_CLASS'] = pd.cut(
        df_known[TARGET_COL],
        bins=COST_BINS,
        labels=COST_LABELS,
        right=True
    )
    print("Cost Bin Distribution:")
    print(df_known['COST_CLASS'].value_counts().sort_index())
    return df_known

def clean_data(df_known, imputer=None):
    """Drop irrelevant columns, fix data types, and impute missing values.

    Cleaning steps
    --------------
    1. Drop columns listed in MODEL_DROP_COLUMNS (IDs, free-text, leaky).
    2. Parse CREATEDDATE to extract PERMIT_YEAR and PERMIT_MONTH.
    3. Coerce NUMERIC_FEATURES columns to float.
    4. Convert BINARY_FEATURES from 'Y'/'N' strings to 1/0 integers.
    5. Fill missing CATEGORICAL_FEATURES values with 'UNKNOWN'.
    6. Impute missing NUMERIC_FEATURES with column median using SimpleImputer.
    7. Treat zero TOTALSQUAREFEET as missing and impute with median.

    Note: RAG_TEXT_COLUMNS (ADDRESS, PROJECTDESCRIPTION, WORKDESCRIPTION)
    are NOT dropped here — they are kept as it is for the RAG pipeline.

    Parameters
    ----------
    df_known : pd.DataFrame
        Known BU permits with COST_CLASS assigned.
    imputer : fitted SimpleImputer or None
        Pass fitted imputer when cleaning the unknown set to prevent
        data leakage. If None, a new imputer is fitted on df_known.

    Returns
    -------
    df_clean : pd.DataFrame
        Cleaned DataFrame ready for feature engineering.
    imputer : fitted SimpleImputer
        Reuse on unknown set to prevent data leakage.
    """
    from sklearn.impute import SimpleImputer
    from capstone.config import RAG_TEXT_COLUMNS

    df_clean = df_known.copy()

    # drop model input columns — keep RAG text columns
    cols_to_drop = [c for c in MODEL_DROP_COLUMNS if c in df_clean.columns]
    df_clean = df_clean.drop(columns=cols_to_drop)

    # parse CREATEDDATE to extract year and month features
    if 'CREATEDDATE' in df_clean.columns:
        df_clean['CREATEDDATE'] = pd.to_datetime(
            df_clean['CREATEDDATE'], format='mixed', errors='coerce'
        )
        df_clean['PERMIT_YEAR']  = df_clean['CREATEDDATE'].dt.year.astype('Int64')
        df_clean['PERMIT_MONTH'] = df_clean['CREATEDDATE'].dt.month.astype('Int64')
        df_clean = df_clean.drop(columns=['CREATEDDATE'])

    # coerce numeric features to float
    for col in NUMERIC_FEATURES:
        if col in df_clean.columns:
            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')

    # convert binary features from 'Y'/'N' strings to 1/0 integers
    for col in BINARY_FEATURES:
        if col in df_clean.columns:
            df_clean[col] = (df_clean[col] == 'Y').astype(int)

    # fill missing categorical values with 'UNKNOWN'
    for col in CATEGORICAL_FEATURES:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].fillna('UNKNOWN')
            df_clean[col] = df_clean[col].astype(str).str.strip().str.upper()
            df_clean[col] = df_clean[col].replace({'NAN': 'UNKNOWN', '': 'UNKNOWN'})

    # impute missing numeric features with median
    num_cols = [c for c in RAW_NUMERIC if c in df_clean.columns]
    df_num = df_clean[num_cols]

    if imputer is None:
        imputer = SimpleImputer(strategy='median')
        imputer.fit(df_num)
    X = imputer.transform(df_num)
    df_clean[num_cols] = pd.DataFrame(X, columns=num_cols, index=df_clean.index)

    # convert year and month back to int after imputation
    df_clean['PERMIT_YEAR']  = df_clean['PERMIT_YEAR'].astype(int)
    df_clean['PERMIT_MONTH'] = df_clean['PERMIT_MONTH'].astype(int)

    # treat zero TOTALSQUAREFEET as missing and impute with median
    if 'TOTALSQUAREFEET' in df_clean.columns:
        df_clean['TOTALSQUAREFEET'] = df_clean['TOTALSQUAREFEET'].replace(0, np.nan)
        median_sqft = imputer.statistics_[num_cols.index('TOTALSQUAREFEET')]
        df_clean['TOTALSQUAREFEET'] = df_clean['TOTALSQUAREFEET'].fillna(median_sqft)

    print(f"Cleaned data shape: {df_clean.shape}")

        # fill missing RAG text columns with 'UNKNOWN'
    for col in RAG_TEXT_COLUMNS:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].fillna('UNKNOWN')

    return df_clean, imputer

def engineer_features(df_clean):
    """Create derived features for Transformer model input.

    Feature engineering steps
    -------------------------
    1. LOG_SQFT      : log1p(TOTALSQUAREFEET) — compresses right-skewed
                       square footage distribution for better model signal.
    2. LOG_UNITS     : log1p(DWELLINGUNITS) — compresses right-skewed
                       dwelling units distribution.
    3. SQFT_PER_UNIT : TOTALSQUAREFEET / DWELLINGUNITS — construction
                       size per dwelling unit, strong signal for cost class.
    4. Binary flags  : Y/N columns encoded to 1/0 for Transformer input.

    Parameters
    ----------
    df_clean : pd.DataFrame
        Cleaned DataFrame from clean_data().

    Returns
    -------
    df_eng : pd.DataFrame
        DataFrame with engineered columns added, ready for encoding.
    """
    df_eng = df_clean.copy()

    # ── Log-compress square footage ────────────────────────────────────────
    df_eng['LOG_SQFT'] = np.log1p(df_eng['TOTALSQUAREFEET'])

    # ── Log-compress dwelling units ────────────────────────────────────────
    df_eng['LOG_UNITS'] = np.log1p(df_eng['DWELLINGUNITS'].clip(lower=0))

    # ── Square footage per dwelling unit ───────────────────────────────────
    df_eng['SQFT_PER_UNIT'] = np.where(
        df_eng['DWELLINGUNITS'] > 0,
        df_eng['TOTALSQUAREFEET'] / df_eng['DWELLINGUNITS'],
        df_eng['TOTALSQUAREFEET']
    )

    
    print(f"Engineered features shape: {df_eng.shape}")
    print(f"New features added: LOG_SQFT, LOG_UNITS, SQFT_PER_UNIT")
    return df_eng

def split_train_val_test(df_eng):
    """Split engineered data into train, validation and test sets.

    Follows Huang et al. (2020) proportions: 65% train, 15% validation, 20% test.
    Uses stratified splitting on COST_CLASS to ensure proportional class representation
    in all three sets.

    Parameters
    ----------
    df_eng : pd.DataFrame
        Engineered DataFrame from engineer_features().

    Returns
    -------
    df_train : pd.DataFrame
        65% training set — stratified by COST_CLASS.
    df_val : pd.DataFrame
        15% validation set — used for early stopping during training.
    df_test : pd.DataFrame
        20% test set — used for final evaluation.
    """
    from sklearn.model_selection import train_test_split

    # First Split — Separate Test Set (20%)
    df_temp, df_test = train_test_split(
        df_eng,
        test_size    = TEST_SIZE,
        random_state = RANDOM_STATE,
        stratify     = df_eng['COST_CLASS']
    )

    # Second Split — Separate Validation Set (15% of original = 15/80 of remaining)
    val_size_adjusted = VAL_SIZE / (1 - TEST_SIZE)
    df_train, df_val = train_test_split(
        df_temp,
        test_size    = val_size_adjusted,
        random_state = RANDOM_STATE,
        stratify     = df_temp['COST_CLASS']
    )

    df_train = df_train.reset_index(drop=True)
    df_val   = df_val.reset_index(drop=True)
    df_test  = df_test.reset_index(drop=True)

    print(f"Train set:      {df_train.shape[0]:,} records (65%)")
    print(f"Validation set: {df_val.shape[0]:,} records (15%)")
    print(f"Test set:       {df_test.shape[0]:,} records (20%)")

    print(f"\nTrain class distribution:")
    print(df_train['COST_CLASS'].value_counts().sort_index())
    print(f"\nValidation class distribution:")
    print(df_val['COST_CLASS'].value_counts().sort_index())
    print(f"\nTest class distribution:")
    print(df_test['COST_CLASS'].value_counts().sort_index())

    return df_train, df_val, df_test