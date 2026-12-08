import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import VarianceThreshold

LEAKAGE_OR_ID_COLS = [
    "Flow ID", "Source IP", "Destination IP", "Timestamp", "Source Port"
]


def create_stratified_splits(
    df: pd.DataFrame,
    target_col: str = "BinaryLabel",
    seed: int = 42
):
    """Split 70% train / 15% val / 15% test with strict stratification."""
    X = df.drop(
        columns=[c for c in LEAKAGE_OR_ID_COLS + ["Label", target_col] if c in df.columns]
    )
    y = df[target_col].values

    # Replace +/-inf with NaN BEFORE splitting (stateless row operation: safe!)
    X = X.replace([np.inf, -np.inf], np.nan)

    # TODO 1: Perform a stratified split: first 70% train, 30% temp.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=seed,
        stratify=y
    )

    # TODO 2: Split temp 50/50 (stratified) into 15% val and 15% test.
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=seed,
        stratify=y_temp
    )

    return X_train, X_val, X_test, y_train, y_val, y_test