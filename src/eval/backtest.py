"""Backtest: Sharpe Ratio strategi dari prediksi model vs buy & hold (data test)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data.fetch_prices import load_config

MODELS = ["LSTM", "Mamba"]


def sharpe(excess, n_days):
    sd = excess.std(ddof=1)
    return np.nan if (sd == 0 or np.isnan(sd)) else float(excess.mean() / sd * np.sqrt(n_days))


def max_drawdown(equity):
    peak = np.maximum.accumulate(equity)
    return float(((equity - peak) / peak).min() * 100)


def run_strategy(r, pos, rf_d, buy_cost, sell_cost):
    prev = np.concatenate([[0.0], pos[:-1]])
    buys = (pos == 1) & (prev == 0)
    sells = (pos == 0) & (prev == 1)
    cost = buys * buy_cost + sells * sell_cost
    ret = pos * r + (1 - pos) * rf_d - cost
    return ret, int(buys.sum())


def summarize(name, ticker, ret, pos, n_trades, rf_d, n_days):
    equity = np.cumprod(1 + ret)
    return {
        "saham": ticker, "strategi": name,
        "Sharpe": sharpe(ret - rf_d, n_days),
        "TotalReturn_%": (equity[-1] - 1) * 100,
        "MaxDD_%": max_drawdown(equity),
        "Trades": n_trades,
        "TimeInMarket_%": float(pos.mean() * 100),
    }, equity


def main():
    cfg = load_config()
    bt = cfg.get("backtest", {})
    rf_annual = bt.get("risk_free_annual", 0.05)
    n_days = bt.get("trading_days", 245)
    buy_cost = bt.get("buy_cost", 0.0015)
    sell_cost = bt.get("sell_cost", 0.0025)
    rf_d = (1 + rf_annual) ** (1 / n_days) - 1

    tables = Path("results/tables")
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    rows = []

    for ticker in [t.replace(".JK", "") for t in cfg["tickers"]]:
        curves, dates = {}, None
        for model in ["BuyHold"] + MODELS:
            if model == "BuyHold":
                df = pd.read_csv(tables / f"pred_Mamba_{ticker}.csv")   # hanya untuk return aktual
                pos = np.ones(len(df))
            else:
                df = pd.read_csv(tables / f"pred_{model}_{ticker}.csv")
                pos = (df["y_pred"].values > 0).astype(float)

            r = np.exp(df["y_true"].values) - 1
            ret, n_trades = run_strategy(r, pos, rf_d, buy_cost, sell_cost)
            row, equity = summarize(model, ticker, ret, pos, n_trades, rf_d, n_days)
            rows.append(row)
            curves[model], dates = equity, pd.to_datetime(df["date"])

        plt.figure(figsize=(9, 4))
        for name, eq in curves.items():
            plt.plot(dates, eq, label=name)
        plt.title(f"Equity curve data test - {ticker}")
        plt.ylabel("Nilai portofolio (awal = 1)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"results/figures/equity_{ticker}.png", dpi=150)
        plt.close()

    report = pd.DataFrame(rows).round(3)
    print(report.to_string(index=False))
    report.to_csv(tables / "backtest_results.csv", index=False)


if __name__ == "__main__":
    main()