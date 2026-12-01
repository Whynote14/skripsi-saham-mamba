"""Bangun fitur, split kronologis, normalisasi (fit di train), dan windowing."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from src.data.fetch_prices import load_config

FEATURES = ["log_ret", "hl_range", "vol_chg"]


def add_features(df):
    df = df.copy()
    df["hl_range"] = (df["High"] - df["Low"]) / df["Close"]
    df["vol_chg"] = np.log(df["Volume"]).diff()
    return df.dropna(subset=FEATURES)


def build(df, window, split):
    df = add_features(df)
    n = len(df)
    train_end = int(n * split["train"])
    val_end = train_end + int(n * split["val"])

    # scaler hanya belajar dari data train
    scaler = StandardScaler().fit(df[FEATURES].iloc[:train_end])
    X_all = scaler.transform(df[FEATURES])
    y_all = df["log_ret"].values
    price = df["Adj Close"].values
    dates = df.index.strftime("%Y-%m-%d").values

    X, y, t_idx = [], [], []
    for i in range(window - 1, n - 1):
        X.append(X_all[i - window + 1: i + 1])   # input: window hari berakhir di i
        y.append(y_all[i + 1])                   # target: log return hari i+1
        t_idx.append(i + 1)
    X, y, t_idx = np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), np.array(t_idx)

    masks = {
        "train": t_idx < train_end,
        "val": (t_idx >= train_end) & (t_idx < val_end),
        "test": t_idx >= val_end,
    }

    out, summary = {}, {}
    for name, m in masks.items():
        out[f"X_{name}"] = X[m]
        out[f"y_{name}"] = y[m]
        out[f"date_{name}"] = dates[t_idx[m]]
        out[f"base_price_{name}"] = price[t_idx[m] - 1]   # harga hari t, untuk rekonstruksi harga
        summary[name] = (int(m.sum()), out[f"date_{name}"][0], out[f"date_{name}"][-1])
    out["scaler_mean"], out["scaler_scale"] = scaler.mean_, scaler.scale_
    return out, summary


def main():
    cfg = load_config()
    proc = Path(cfg["paths"]["processed"])
    rows = []
    for p in sorted(proc.glob("*_clean.csv")):
        ticker = p.stem.replace("_clean", "")
        df = pd.read_csv(p, index_col="Date", parse_dates=True)
        out, summary = build(df, cfg["window_size"], cfg["split"])
        np.savez_compressed(proc / f"{ticker}_windows.npz", **out)
        for name, (cnt, d0, d1) in summary.items():
            rows.append({"saham": ticker, "split": name, "sampel": cnt, "mulai": d0, "akhir": d1})
        print(f"{ticker}: X_train {out['X_train'].shape}, X_val {out['X_val'].shape}, X_test {out['X_test'].shape}")

    report = pd.DataFrame(rows)
    print(report.to_string(index=False))
    report.to_csv("results/tables/split_summary.csv", index=False)


if __name__ == "__main__":
    main()