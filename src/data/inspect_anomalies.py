"""Tampilkan baris volume nol, return ekstrem, dan gap panjang untuk diperiksa manual."""
from pathlib import Path
import pandas as pd
from src.data.fetch_prices import load_config


def main():
    cfg = load_config()
    for p in sorted(Path(cfg["paths"]["raw"]).glob("*.csv")):
        df = pd.read_csv(p, index_col="Date", parse_dates=True)
        df["ret"] = df["Close"].pct_change()
        df["gap_hari"] = df.index.to_series().diff().dt.days
        print(f"\n===== {p.stem} =====")

        print("\n-- Volume nol --")
        print(df[df["Volume"] == 0][["Open", "High", "Low", "Close", "Volume"]])

        print("\n-- Return ekstrem (>20%) --")
        idx = df.index[df["ret"].abs() > 0.20]
        for d in idx:
            i = df.index.get_loc(d)
            print(df.iloc[max(i - 1, 0): i + 2][["Close", "Volume", "ret"]], "\n")

        print("-- Gap > 5 hari --")
        g = df[df["gap_hari"] > 5]
        print(g[["gap_hari"]].assign(sebelum=df.index.to_series().shift(1)[g.index]))


if __name__ == "__main__":
    main()