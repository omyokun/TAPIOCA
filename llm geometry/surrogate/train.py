"""
Phase 2: For each target layer, learn W such that W @ x ≈ y under MSE.

Three things happen per layer:
  1. Compute closed-form W* = Yᵀ X (XᵀX)⁻¹  (reference ceiling)
  2. Train W via AdamW, initialized to identity, cosine LR schedule
  3. Save best-val W to W_matrices/W_layer_ℓ.pt

Note on shapes:
  X, Y are (N, d). We want W @ x = y for column vectors.
  In batched matmul: pred = X @ Wᵀ  (so predicted_y has shape (N, d)).
  Thus W is (d_out, d_in) = (d, d).
"""
import json
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import config as C


@torch.no_grad()
def closed_form_W(X: torch.Tensor, Y: torch.Tensor, ridge: float = 1e-4) -> torch.Tensor:
    """
    Solve min_W ||X Wᵀ - Y||² in closed form with tiny ridge for stability.
    Returns W of shape (d, d).
    """
    # X: (N, d), Y: (N, d). All in fp32 on device.
    d = X.shape[1]
    XtX = X.T @ X                                   # (d, d)
    XtX.add_(torch.eye(d, device=X.device) * ridge)
    XtY = X.T @ Y                                   # (d, d)
    # Solve XtX @ A = XtY  =>  A = (d, d). Then W = Aᵀ so that X @ Wᵀ = X @ A = prediction.
    A = torch.linalg.solve(XtX, XtY)
    W = A.T.contiguous()
    return W


@torch.no_grad()
def eval_W(W: torch.Tensor, X: torch.Tensor, Y: torch.Tensor, chunk: int = 8192):
    """Return mean MSE, mean cosine similarity, and relative MSE vs identity baseline."""
    mse_sum, cos_sum, n = 0.0, 0.0, 0
    mse_id_sum = 0.0
    for i in range(0, X.shape[0], chunk):
        xb = X[i : i + chunk]
        yb = Y[i : i + chunk]
        pred = xb @ W.T
        err = pred - yb
        mse_sum += (err.pow(2).sum()).item()
        # cosine sim per row
        pn = pred.norm(dim=-1).clamp_min(1e-8)
        yn = yb.norm(dim=-1).clamp_min(1e-8)
        cos_sum += ((pred * yb).sum(dim=-1) / (pn * yn)).sum().item()
        # identity baseline MSE
        mse_id_sum += ((xb - yb).pow(2).sum()).item()
        n += xb.shape[0]
    d = X.shape[1]
    return {
        "mse": mse_sum / (n * d),
        "cos": cos_sum / n,
        "mse_identity": mse_id_sum / (n * d),
        "mse_ratio_vs_identity": (mse_sum / (n * d)) / max(mse_id_sum / (n * d), 1e-12),
    }


def train_one_layer(layer_id: int):
    print(f"\n{'=' * 60}\nLayer {layer_id}\n{'=' * 60}")
    path = C.ACTIVATIONS_DIR / f"layer_{layer_id}.pt"
    data = torch.load(path)
    X, Y = data["x"].float(), data["y"].float()       # fp32 for the fit
    N, d = X.shape
    print(f"Loaded {N:,} pairs,  d={d}")

    # shuffle + split
    g = torch.Generator().manual_seed(C.RANDOM_SEED + layer_id)
    perm = torch.randperm(N, generator=g)
    X, Y = X[perm], Y[perm]
    n_val = int(C.VAL_FRAC * N)
    X_val, Y_val = X[:n_val].to(C.DEVICE), Y[:n_val].to(C.DEVICE)
    X_tr, Y_tr = X[n_val:], Y[n_val:]                 # keep on CPU, stream to GPU
    print(f"Train: {X_tr.shape[0]:,}   Val: {X_val.shape[0]:,}")

    # ---- 1. Closed-form reference ----
    print("Computing closed-form W* ...")
    t0 = time.time()
    # use a subsample if training set is huge, to fit XtX comfortably
    Xcf = X_tr[: min(100_000, X_tr.shape[0])].to(C.DEVICE)
    Ycf = Y_tr[: min(100_000, Y_tr.shape[0])].to(C.DEVICE)
    W_star = closed_form_W(Xcf, Ycf)
    cf_metrics = eval_W(W_star, X_val, Y_val)
    print(f"  closed-form val MSE = {cf_metrics['mse']:.6e}   cos = {cf_metrics['cos']:.4f}")
    print(f"  identity   val MSE = {cf_metrics['mse_identity']:.6e}")
    print(f"  ratio (W*/I) = {cf_metrics['mse_ratio_vs_identity']:.4f}   (lower = W beats skip)")
    print(f"  (closed-form took {time.time()-t0:.1f}s)")
    del Xcf, Ycf

    # ---- 2. SGD with identity init ----
    print("\nTraining W with SGD ...")
    W = torch.eye(d, device=C.DEVICE) if C.INIT_AS_IDENTITY else torch.randn(d, d, device=C.DEVICE) * 0.01
    W = nn.Parameter(W)
    opt = torch.optim.AdamW([W], lr=C.LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=C.EPOCHS)

    loader = DataLoader(
        TensorDataset(X_tr, Y_tr),
        batch_size=C.BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )

    history = []
    best_val = float("inf")
    best_W = W.detach().clone()

    # initial eval (should equal identity baseline)
    init_metrics = eval_W(W.detach(), X_val, Y_val)
    print(f"  [init] val MSE = {init_metrics['mse']:.6e}  cos = {init_metrics['cos']:.4f}")

    for epoch in range(1, C.EPOCHS + 1):
        W.requires_grad_(True)
        run_loss, run_n = 0.0, 0
        for xb, yb in loader:
            xb = xb.to(C.DEVICE, non_blocking=True)
            yb = yb.to(C.DEVICE, non_blocking=True)
            pred = xb @ W.T
            loss = (pred - yb).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([W], C.GRAD_CLIP)
            opt.step()
            run_loss += loss.item() * xb.shape[0]
            run_n += xb.shape[0]
        sched.step()

        tr_mse = run_loss / run_n
        val_metrics = eval_W(W.detach(), X_val, Y_val)
        log_row = {
            "epoch": epoch,
            "lr": sched.get_last_lr()[0],
            "train_mse": tr_mse,
            "val_mse": val_metrics["mse"],
            "val_cos": val_metrics["cos"],
            "val_ratio_vs_identity": val_metrics["mse_ratio_vs_identity"],
        }
        history.append(log_row)
        print(
            f"  epoch {epoch:>2d}  lr={log_row['lr']:.2e}  "
            f"train={tr_mse:.6e}  val={val_metrics['mse']:.6e}  "
            f"cos={val_metrics['cos']:.4f}  ratio={val_metrics['mse_ratio_vs_identity']:.4f}"
        )
        if val_metrics["mse"] < best_val:
            best_val = val_metrics["mse"]
            best_W = W.detach().clone()

    # ---- 3. Save ----
    w_path = C.W_DIR / f"W_layer_{layer_id}.pt"
    torch.save(best_W.cpu(), w_path)
    print(f"\nSaved best W to {w_path}")
    print(f"  best val MSE (SGD)         = {best_val:.6e}")
    print(f"  closed-form val MSE        = {cf_metrics['mse']:.6e}")
    print(f"  gap (SGD - CF) / CF        = {(best_val - cf_metrics['mse'])/max(cf_metrics['mse'],1e-12):+.2%}")

    # save per-layer log + closed-form W for reference
    torch.save(W_star.cpu(), C.W_DIR / f"W_closedform_layer_{layer_id}.pt")
    log_path = C.LOGS_DIR / f"train_layer_{layer_id}.json"
    with open(log_path, "w") as f:
        json.dump(
            {
                "layer": layer_id,
                "closed_form": cf_metrics,
                "sgd_best_val_mse": best_val,
                "history": history,
            },
            f,
            indent=2,
        )
    return {"layer": layer_id, "best_val_mse": best_val, "closed_form_val_mse": cf_metrics["mse"]}


def main():
    summary = []
    for l in C.TARGET_LAYERS:
        summary.append(train_one_layer(l))

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'layer':>6}  {'sgd_val_mse':>14}  {'closed_form':>14}  {'gap':>8}")
    for row in summary:
        gap = (row["best_val_mse"] - row["closed_form_val_mse"]) / max(row["closed_form_val_mse"], 1e-12)
        print(f"{row['layer']:>6}  {row['best_val_mse']:>14.4e}  "
              f"{row['closed_form_val_mse']:>14.4e}  {gap:>+8.2%}")

    with open(C.LOGS_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()