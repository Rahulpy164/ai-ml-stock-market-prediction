
import pandas as pd, numpy as np, joblib
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
FEATURES_FILE = OUT_DIR / "engineered_features.csv"
MODELS_DIR = OUT_DIR / "models"

def sharpe(series, freq=252):
    m = series.mean()
    s = series.std(ddof=0)
    if s == 0:
        return 0.0
    return (m / s) * (freq**0.5)

def max_drawdown(cum):
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak) / peak
    return dd.min()

def run_backtest(feat_df):
    reg = joblib.load(MODELS_DIR / "ridge_return.joblib")
    clf = joblib.load(MODELS_DIR / "logit_up.joblib")
    dates = sorted(feat_df["Date"].unique())
    split = int(len(dates)*0.85)
    if split<=0:
        print("Not enough dates for split.")
        return
    train_end = dates[split-1]
    test = feat_df[feat_df["Date"] > train_end].copy().reset_index(drop=True)
    feat_cols = [c for c in feat_df.columns if c not in ["Date","Ticker","Target_Return_1D","Target_Close_1D","Target_Up","Return","LogReturn","Close","Open","High","Low","Volume"]]
    X_test = test[feat_cols].fillna(0.0)
    test["Pred_Return"] = reg.predict(X_test)
    test["Prob_Up"] = clf.predict_proba(X_test)[:,1]
    test["Signal"] = (test["Pred_Return"] > 0).astype(int)
    test["PnL"] = test["Signal"] * test["Target_Return_1D"]
    daily = test.groupby("Date").apply(lambda g: g["PnL"].mean() if g["Signal"].sum()>0 else 0.0).sort_index()
    daily = daily.rename("Strategy")
    bench = feat_df[feat_df["Date"] > train_end].groupby("Date")["Return"].mean().sort_index().rename("Benchmark")
    bt = pd.concat([daily, bench], axis=1).fillna(0.0)
    perf = {}
    for col in bt.columns:
        cum = (1 + bt[col]).cumprod()
        perf[col] = {
            "TotalReturn(%)": (cum.iloc[-1]-1)*100,
            "Sharpe": sharpe(bt[col]),
            "MaxDrawdown(%)": max_drawdown(cum)*100,
            "AvgDailyRet(%)": bt[col].mean()*100
        }
    perf_df = pd.DataFrame(perf).T
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bt.to_csv(OUT_DIR / "backtest_results.csv", index=True)
    perf_df.to_csv(OUT_DIR / "performance_summary.csv", index=True)
    test[["Date","Ticker","Pred_Return","Prob_Up","Target_Return_1D","Signal","PnL"]].to_csv(OUT_DIR / "signals_test_sample.csv", index=False)
    (1+bt).cumprod().to_csv(OUT_DIR / "equity_curve.csv", index=True)
    print("Backtest outputs saved to outputs/")

def main():
    if not FEATURES_FILE.exists():
        print("Engineered features not found. Run preprocess.py first.")
        return
    feat_df = pd.read_csv(FEATURES_FILE, parse_dates=["Date"])
    run_backtest(feat_df)

if __name__ == "__main__":
    main()
