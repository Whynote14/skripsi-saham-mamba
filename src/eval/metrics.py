"""Metrik evaluasi: error harga (setelah rekonstruksi dari log return) dan akurasi arah."""
import numpy as np


def evaluate(y_true_ret, y_pred_ret, base_price):
    # rekonstruksi harga hari t+1 dari harga hari t dan log return
    p_true = base_price * np.exp(y_true_ret)
    p_pred = base_price * np.exp(y_pred_ret)
    err = p_true - p_pred

    if np.all(y_pred_ret == 0):                 # Naive tidak punya arah
        da = np.nan
    else:
        da = float(np.mean(np.sign(y_true_ret) == np.sign(y_pred_ret)) * 100)

    return {
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAE": float(np.mean(np.abs(err))),
        "MAPE_%": float(np.mean(np.abs(err / p_true)) * 100),
        "DirAcc_%": da,
    }