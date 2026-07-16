import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder


TARGET = "Churn"
DROP_COLS = ["customerID"]
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
ORDINAL_FEATURES = ["Contract"]
PASSTHROUGH_FEATURES = ["SeniorCitizen"]
CONTRACT_ORDER = [["Month-to-month", "One year", "Two year"]]


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    df = df.drop(columns=DROP_COLS)
    return df


def split_X_y(df: pd.DataFrame):
    y = (df[TARGET] == "Yes").astype(int)
    X = df.drop(columns=[TARGET])
    return X, y


def get_nominal_features(X: pd.DataFrame) -> list[str]:
    known = NUMERIC_FEATURES + ORDINAL_FEATURES + PASSTHROUGH_FEATURES
    return [c for c in X.columns if c not in known]


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """
      numeric     -> StandardScaler
      ordinal     -> OrdinalEncoder (explicit order)
      nominal     -> OneHotEncoder
      binary 0/1  -> passthrough
    """
    nominal_features = get_nominal_features(X)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("ord", OrdinalEncoder(categories=CONTRACT_ORDER), ORDINAL_FEATURES),
            (
                "nom",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                nominal_features,
            ),
            ("pass", "passthrough", PASSTHROUGH_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor
