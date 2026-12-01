"""Prosedur training bersama (early stopping, target di-scale dengan std train)."""
import copy
import numpy as np
import torch
from torch import nn


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_windows(path):
    return dict(np.load(path, allow_pickle=True))


def fit(model, d, epochs=100, lr=1e-3, batch=64, patience=10):
    ys = float(np.std(d["y_train"]))            # std hanya dari train
    Xtr, ytr = torch.tensor(d["X_train"]), torch.tensor(d["y_train"] / ys)
    Xva, yva = torch.tensor(d["X_val"]), torch.tensor(d["y_val"] / ys)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best, best_state, wait = float("inf"), None, 0

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val = loss_fn(model(Xva), yva).item()
        if val < best - 1e-6:
            best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    return model, ys


def predict(model, X, ys):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X)).numpy() * ys