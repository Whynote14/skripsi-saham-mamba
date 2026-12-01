"""Ambil data harga harian saham dari Yahoo Finance sesuai configs/config.yaml."""
from pathlib import Path
import pandas as pd
import yaml
import yfinance as yf


def load_config(path="configs/config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fetch_ticker(ticker, start, end):
    df = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=False)
    if df.empty:
        raise ValueError(f"Data kosong untuk {ticker}")
    df.index = df.index.tz_localize(None)      # buang timezone
    df.index.name = "Date"
    keep = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    return df[keep]


def main():
    cfg = load_config()
    raw_dir = Path(cfg["paths"]["raw"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    for t in cfg["tickers"]:
        df = fetch_ticker(t, cfg["start_date"], cfg["end_date"])
        out = raw_dir / f"{t.replace('.JK', '')}.csv"
        df.to_csv(out)
        print(f"{t}: {len(df)} baris, {df.index.min().date()} s.d. {df.index.max().date()} -> {out}")


if __name__ == "__main__":
    main()