"""Bersihkan data mentah: buang hari tanpa transaksi, hitung log return, simpan ke data/processed."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.data.fetch_prices import load_config


def clean(df):
    n_awal = len(df)
    df = df[~df.index.duplicated(keep="first")].sort_index()

    n_volume_nol = int((df["Volume"] == 0).sum())
    df = df[df["Volume"] > 0].copy()

    # log return dari Adj Close agar dividen/aksi korporasi tidak terbaca sebagai lonjakan
    df["log_ret"] = np.log(df["Adj Close"]).diff()
    df = df.dropna(subset=["log_ret"])

    return df, {"baris_awal": n_awal, "dibuang_volume_nol": n_volume_nol, "baris_akhir": len(df)}


def main():
    cfg = load_config()
    raw_dir, out_dir = Path(cfg["paths"]["raw"]), Path(cfg["paths"]["processed"])
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for p in sorted(raw_dir.glob("*.csv")):
        df = pd.read_csv(p, index_col="Date", parse_dates=True)
        df, info = clean(df)
        df.to_csv(out_dir / f"{p.stem}_clean.csv")
        rows.append({"saham": p.stem, **info})

    report = pd.DataFrame(rows)
    print(report.to_string(index=False))
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    report.to_csv("results/tables/cleaning_summary.csv", index=False)


if __name__ == "__main__":
    main()