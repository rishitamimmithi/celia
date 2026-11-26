"""GRU classifier with optional next-frame pretraining, plus the sampled supervised training loop."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn

from .metrics import pr_auc


class GRUClassifier(nn.Module):
    def __init__(self, input_size: int = 2, hidden: int = 64, n_extra: int = 0):
        """n_extra > 0: the last n_extra channels of x are time-constant side inputs (e.g. a one-hot marker);
        they skip the GRU and are concatenated to its final hidden state before the head."""
        super().__init__()
        self.n_in = input_size
        self.gru = nn.GRU(input_size, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden + n_extra, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(x[..., :self.n_in])
        z = h[-1] if x.shape[-1] == self.n_in else torch.cat([h[-1], x[:, 0, self.n_in:]], dim=1)
        return self.head(z).squeeze(-1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def normalise(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean) / std).astype(np.float32)


def channel_stats(x_train: np.ndarray):
    """Per-channel mean/std over the training windows only."""
    mean = x_train.reshape(-1, x_train.shape[-1]).mean(0)
    std = x_train.reshape(-1, x_train.shape[-1]).std(0)
    return mean, np.where(std > 0, std, 1.0)


@torch.no_grad()
def predict_logits(model: nn.Module, x: np.ndarray, device, batch: int = 8192) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        out.append(model(torch.from_numpy(x[i:i + batch]).to(device)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def pretrain(model: GRUClassifier, x_train: np.ndarray, device, epochs: int, seed: int, lr: float = 1e-3,
             batch: int = 1024, max_windows: int | None = None, log=print) -> list:
    """Next-frame prediction (MSE) inside each training window: states for frames 0..T-2 predict frames 1..T-1."""
    ssl_head = nn.Linear(model.gru.hidden_size, model.n_in).to(device)
    opt = torch.optim.Adam(list(model.gru.parameters()) + list(ssl_head.parameters()), lr=lr)
    rng = np.random.default_rng(seed + 10_000)
    losses = []
    for ep in range(epochs):
        model.train()
        idx = rng.permutation(len(x_train))
        if max_windows:
            idx = idx[:max_windows]
        tot, n = 0.0, 0
        for i in range(0, len(idx), batch):
            xb = torch.from_numpy(x_train[idx[i:i + batch]][..., :model.n_in]).to(device)
            out, _ = model.gru(xb[:, :-1])
            loss = nn.functional.mse_loss(ssl_head(out), xb[:, 1:])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
            n += len(xb)
        losses.append(tot / n)
        log(f"  pretrain epoch {ep + 1}/{epochs}  mse {losses[-1]:.4f}")
    return losses


def finetune(model: GRUClassifier, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
             device, seed: int, max_epochs: int = 20, patience: int = 3, neg_frac: float = 0.2, lr: float = 1e-3,
             batch: int = 512, log=print) -> dict:
    """All positives + a fresh `neg_frac` sample of negatives each epoch; BCE with pos_weight = neg/pos of the
    sampled set; early stopping on validation PR-AUC (best checkpoint restored)."""
    pos = np.flatnonzero(y_train == 1)
    neg = np.flatnonzero(y_train == 0)
    n_neg = max(1, int(round(neg_frac * len(neg))))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    best = dict(score=-1.0, epoch=0, state=None)
    bad, history = 0, []
    for ep in range(1, max_epochs + 1):
        t0 = time.time()
        idx = np.concatenate([pos, rng.choice(neg, n_neg, replace=False)])
        rng.shuffle(idx)
        pw = torch.tensor(n_neg / max(1, len(pos)), dtype=torch.float32, device=device)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
        model.train()
        tot = 0.0
        for i in range(0, len(idx), batch):
            b = idx[i:i + batch]
            xb = torch.from_numpy(x_train[b]).to(device)
            yb = torch.from_numpy(y_train[b].astype(np.float32)).to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        val_pr = pr_auc(y_val, predict_logits(model, x_val, device))
        val_pr = -1.0 if val_pr is None else val_pr
        history.append(dict(epoch=ep, train_loss=tot / len(idx), val_pr_auc=val_pr))
        log(f"  epoch {ep:2d}  loss {tot / len(idx):.4f}  val PR-AUC {val_pr:.4f}  ({time.time() - t0:.1f}s)")
        if val_pr > best["score"]:
            best.update(score=val_pr, epoch=ep, state=copy.deepcopy(model.state_dict()))
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best["state"])
    return dict(best_epoch=best["epoch"], epochs_run=len(history), best_val_pr_auc=best["score"], history=history)
