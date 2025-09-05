
import joblib
from pathlib import Path
import pandas as pd, numpy as np
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
FEATURES_FILE = OUT_DIR / "engineered_features.csv"

def get_features(df):
    exclude = ["Date","Ticker","Target_Return_1D","Target_Up","Target_Close_1D","Return","LogReturn","Close","Open","High","Low","Volume"]
    feat_cols = [c for c in df.columns if c not in exclude]
    return feat_cols

def train_all(feat_df):
    models_dir = OUT_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    feat_cols = get_features(feat_df)
    X = feat_df[feat_cols].fillna(0.0)
    y_reg = feat_df["Target_Return_1D"].values
    y_clf = feat_df["Target_Up"].values
    reg_pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0, random_state=42))])
    reg_pipe.fit(X, y_reg)
    joblib.dump(reg_pipe, models_dir / "ridge_return.joblib")
    clf_pipe = Pipeline([("scaler", StandardScaler()), ("logit", LogisticRegression(max_iter=500))])
    clf_pipe.fit(X, y_clf)
    joblib.dump(clf_pipe, models_dir / "logit_up.joblib")
    rf = RandomForestRegressor(n_estimators=30, random_state=42, n_jobs=1)
    rf.fit(X, y_reg)
    joblib.dump(rf, models_dir / "rf_return.joblib")
    print(f"Saved models to {models_dir}")

def main():
    if not FEATURES_FILE.exists():
        print("Engineered features not found. Run preprocess.py first.")
        return
    feat_df = pd.read_csv(FEATURES_FILE)
    train_all(feat_df)

if __name__ == "__main__":
    main()
