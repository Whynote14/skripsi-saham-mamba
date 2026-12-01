"""Metrik evaluasi: error harga (setelah rekonstruksi dari log return) dan akurasi arah."""
import numpy as np


def evaluate(y_true_ret, y_pred_ret, base_price):
    p_true = base_price * np.exp(y_true_ret)
    p_pred = base_price * np.exp(y_pred_ret)
    err = p_true - p_pred

    moving = y_true_ret != 0                      # hari saat harga benar-benar berubah
    if np.all(y_pred_ret == 0) or moving.sum() == 0:
        da = np.nan                               # Naive tidak punya arah
    else:
        da = float(np.mean(np.sign(y_true_ret[moving]) == np.sign(y_pred_ret[moving])) * 100)

    return {
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAE": float(np.mean(np.abs(err))),
        "MAPE_%": float(np.mean(np.abs(err / p_true)) * 100),
        "DirAcc_%": da,
        "Flat_days_%": float(np.mean(~moving) * 100),
    }