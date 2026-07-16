from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from preprocessing import load_and_clean, split_X_y, build_preprocessor


ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "raw" / "telco_churn.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"


def build_final_model(X, y) -> Pipeline:
    scale_pos_weight = (y == 0).sum() / (y == 1).sum()

    pipe = Pipeline(steps=[
        ("prep", build_preprocessor(X)),
        ("model", XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.03,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )),
    ])
    return pipe


def main():
    df = load_and_clean(str(DATA_PATH))
    X, y = split_X_y(df)

    pipe = build_final_model(X, y)
    pipe.fit(X, y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    print(f"Model saved: {MODEL_PATH}")


if __name__ == "__main__":
    main()
