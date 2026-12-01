"""Baseline: Naive (harga kemarin) dan LSTM, evaluasi di data test."""
from pathlib import Path
import numpy as np
import pandas as pd
from torch import nn
from src.data.fetch_prices import load_config
from src.eval.metrics import evaluate
from src.models.train import set_seed, load_windows, fit, predict


class LSTMModel(nn.Module):
    def __init__(self, n_features, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def main():
    cfg = load_config()
    proc = Path(cfg["paths"]["processed"])
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    rows = []

    for p in sorted(proc.glob("*_windows.npz")):
        ticker = p.stem.replace("_windows", "")
        d = load_windows(p)
        y_true, base = d["y_test"], d["base_price_test"]

        # 1) Naive: prediksi return = 0 (harga besok = harga hari ini)
        preds = {"Naive": np.zeros_like(y_true)}

        # 2) LSTM
        set_seed(cfg["seed"])
        model, ys = fit(LSTMModel(d["X_train"].shape[2]), d)
        preds["LSTM"] = predict(model, d["X_test"], ys)

        for name, y_pred in preds.items():
            rows.append({"saham": ticker, "model": name, **evaluate(y_true, y_pred, base)})
            pd.DataFrame({"date": d["date_test"], "y_true": y_true,
                          "y_pred": y_pred, "base_price": base}
                         ).to_csv(f"results/tables/pred_{name}_{ticker}.csv", index=False)
        print(f"{ticker} selesai")

    report = pd.DataFrame(rows).round(3)
    print(report.to_string(index=False))
    report.to_csv("results/tables/baseline_results.csv", index=False)


if __name__ == "__main__":
    main()