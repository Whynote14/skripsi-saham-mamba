"""Cek kualitas data harga mentah, hasilnya disimpan ke results/tables/data_quality.csv."""
from pathlib import Path
import pandas as pd
from src.data.fetch_prices import load_config


def check(path):
    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    ret = df["Close"].pct_change()
    gaps = df.index.to_series().diff().dt.days

    return {
        "saham": Path(path).stem,
        "baris": len(df),
        "mulai": df.index.min().date(),
        "akhir": df.index.max().date(),
        "nilai_kosong": int(df.isna().sum().sum()),
        "tanggal_duplikat": int(df.index.duplicated().sum()),
        "volume_nol": int((df["Volume"] == 0).sum()),
        "harga_nol_atau_negatif": int((df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1).sum()),
        "return_ekstrem_>20%": int((ret.abs() > 0.20).sum()),
        "gap_>5_hari": int((gaps > 5).sum()),
        "gap_terpanjang_hari": int(gaps.max()),
    }


def main():
    cfg = load_config()
    raw_dir = Path(cfg["paths"]["raw"])
    rows = [check(p) for p in sorted(raw_dir.glob("*.csv"))]
    report = pd.DataFrame(rows)
    print(report.T.to_string(header=False))

    out = Path("results/tables/data_quality.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out, index=False)


if __name__ == "__main__":
    main()