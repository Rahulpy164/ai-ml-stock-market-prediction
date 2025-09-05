
import glob, os
import pandas as pd, numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"

def standardize_columns(df):
    rename = {}
    for c in df.columns:
        cl = c.lower().strip()
        if cl in ["date","timestamp","time"]:
            rename[c] = "Date"
        elif cl.startswith("open"):
            rename[c] = "Open"
        elif cl.startswith("high"):
            rename[c] = "High"
        elif cl.startswith("low"):
            rename[c] = "Low"
        elif "close" in cl:
            rename[c] = "Close"
        elif "volume" in cl or "quantity" in cl:
            rename[c] = "Volume"
        elif cl in ["ticker","symbol","name"]:
            rename[c] = "Ticker"
    return df.rename(columns=rename)

def load_all_csvs(folder):
    files = glob.glob(str(folder / "*.csv"))
    frames = []
    for f in files:
        try:
            df = pd.read_csv(f)
        except Exception:
            df = pd.read_csv(f, encoding="latin-1")
        df = standardize_columns(df)
        if "Date" not in df.columns:
            continue
        if "Ticker" not in df.columns:
            name = Path(f).stem
            df["Ticker"] = name.upper()
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"])
        for col in ["Open","High","Low","Close","Volume"]:
            if col not in df.columns:
                df[col] = np.nan
        df = df[["Date","Open","High","Low","Close","Volume","Ticker"]]
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["Date","Open","High","Low","Close","Volume","Ticker"])
    data = pd.concat(frames, ignore_index=True)
    for c in ["Open","High","Low","Close","Volume"]:
        data[c] = pd.to_numeric(data[c], errors="coerce")
    data = data.dropna(subset=["Open","High","Low","Close","Volume"])
    data = data.sort_values(["Ticker","Date"]).reset_index(drop=True)
    return data

def add_indicators(df):
    df = df.copy()
    df["Return"] = df.groupby("Ticker")["Close"].pct_change()
    df["LogReturn"] = np.log1p(df["Return"])
    df["HL_Pct"] = (df["High"] - df["Low"]) / df["Close"]
    df["OC_Pct"] = (df["Close"] - df["Open"]) / df["Open"]
    for w in [5,10,20]:
        df[f"MA_{w}"] = df.groupby("Ticker")["Close"].transform(lambda x: x.rolling(w).mean())
        df[f"STD_{w}"] = df.groupby("Ticker")["Close"].transform(lambda x: x.rolling(w).std())
        df[f"RVOL_{w}"] = df.groupby("Ticker")["Volume"].transform(lambda x: x.rolling(w).mean())
        df[f"Rtn_{w}"] = df.groupby("Ticker")["Return"].transform(lambda x: x.rolling(w).mean())
    def rsi(series, period=14):
        delta = series.diff()
        up = delta.clip(lower=0)
        down = -1 * delta.clip(upper=0)
        roll_up = up.rolling(period).mean()
        roll_down = down.rolling(period).mean()
        rs = roll_up / (roll_down + 1e-9)
        return 100 - (100 / (1 + rs))
    df["RSI_14"] = df.groupby("Ticker")["Close"].transform(rsi)
    ema12 = df.groupby("Ticker")["Close"].transform(lambda x: x.ewm(span=12, adjust=False).mean())
    ema26 = df.groupby("Ticker")["Close"].transform(lambda x: x.ewm(span=26, adjust=False).mean())
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df.groupby("Ticker")["MACD"].transform(lambda x: x.ewm(span=9, adjust=False).mean())
    df["PrevClose"] = df.groupby("Ticker")["Close"].shift(1)
    tr1 = df["High"] - df["Low"]
    tr2 = (df["High"] - df["PrevClose"]).abs()
    tr3 = (df["Low"] - df["PrevClose"]).abs()
    df["TR"] = np.maximum.reduce([tr1.fillna(0).values, tr2.fillna(0).values, tr3.fillna(0).values])
    df["ATR_14"] = df.groupby("Ticker")["TR"].transform(lambda x: x.rolling(14).mean())
    ma20 = df.groupby("Ticker")["Close"].transform(lambda x: x.rolling(20).mean())
    std20 = df.groupby("Ticker")["Close"].transform(lambda x: x.rolling(20).std())
    df["BB_Width"] = (2*std20) / (ma20 + 1e-9)
    updown = df.groupby("Ticker")["Close"].diff().fillna(0.0)
    updown = np.sign(updown)
    df["OBV"] = (updown * df["Volume"]).groupby(df["Ticker"]).cumsum()
    df["Target_Return_1D"] = df.groupby("Ticker")["Return"].shift(-1)
    df["Target_Up"] = (df["Target_Return_1D"] > 0).astype(int)
    df = df.drop(columns=["PrevClose","TR"], errors="ignore")
    df = df.dropna().reset_index(drop=True)
    return df

def main():
    data = load_all_csvs(DATA_DIR)
    if data.empty:
        print("No CSV files found in data/. Please place OHLCV CSV files there.")
        return
    feat = add_indicators(data)
    OUT_DIR.mkdir(exist_ok=True)
    out_path = OUT_DIR / "engineered_features.csv"
    feat.to_csv(out_path, index=False)
    print(f"Engineered features saved to {out_path}")

if __name__ == "__main__":
    main()
