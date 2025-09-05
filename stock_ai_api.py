
import joblib
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = BASE.parent / "outputs"
MODELS = OUT / "models"

class StockAI:
    def __init__(self):
        self.reg = None
        self.clf = None
        self.feature_cols = None

    def load_models(self):
        if (MODELS / "ridge_return.joblib").exists() and (MODELS / "logit_up.joblib").exists():
            self.reg = joblib.load(MODELS / "ridge_return.joblib")
            self.clf = joblib.load(MODELS / "logit_up.joblib")
            print("Models loaded.")
            return True
        return False

    def predict(self, feat_df):
        if not self.load_models():
            raise RuntimeError("Models missing. Run src/train.py to create models.")
        if self.feature_cols is None:
            self.feature_cols = [c for c in feat_df.columns if c not in ['Date','Ticker','Target_Return_1D','Target_Up','Target_Close_1D','Return','LogReturn','Close','Open','High','Low','Volume']]
        X = feat_df[self.feature_cols].fillna(0.0)
        preds = self.reg.predict(X)
        prob = self.clf.predict_proba(X)[:,1]
        out = feat_df.copy()
        out['Pred_Return'] = preds
        out['Prob_Up'] = prob
        return out[['Date','Ticker','Close','Pred_Return','Prob_Up']]
