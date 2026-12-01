"""Latih dan evaluasi Mamba (harga saja) dengan prosedur yang sama seperti baseline."""
from pathlib import Path
import pandas as pd
from src.data.fetch_prices import load_config
from src.eval.metrics import evaluate
from src.models.mamba import MambaModel
from src.models.train import set_seed, load_windows, fit, predict


def main():
    cfg = load_config()
    proc = Path(cfg["paths"]["processed"])
    rows = []

    for p in sorted(proc.glob("*_windows.npz")):
        ticker = p.stem.replace("_windows", "")
        d = load_windows(p)

        set_seed(cfg["seed"])
        model, ys = fit(MambaModel(d["X_train"].shape[2]), d)
        y_pred = predict(model, d["X_test"], ys)

        rows.append({"saham": ticker, "model": "Mamba", **evaluate(d["y_test"], y_pred, d["base_price_test"])})
        pd.DataFrame({"date": d["date_test"], "y_true": d["y_test"], "y_pred": y_pred,
                      "base_price": d["base_price_test"]}
                     ).to_csv(f"results/tables/pred_Mamba_{ticker}.csv", index=False)
        print(f"{ticker} selesai")

    report = pd.DataFrame(rows).round(3)
    print(report.to_string(index=False))
    report.to_csv("results/tables/mamba_results.csv", index=False)


if __name__ == "__main__":
    main()