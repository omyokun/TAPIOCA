"""
Phase 3: Evaluate each saved W_ℓ on held-out activations.

Reports for each layer:
  - MSE of Wx vs y
  - Cosine similarity
  - MSE of identity map (x vs y) for comparison
  - MSE ratio (lower than 1 means W beats skip-connection)
"""
import json
import torch

import config as C
from train import eval_W


def main():
    results = []
    for l in C.TARGET_LAYERS:
        data = torch.load(C.ACTIVATIONS_DIR / f"layer_{l}.pt")
        X, Y = data["x"].float().to(C.DEVICE), data["y"].float().to(C.DEVICE)

        # use the same val split seed as training
        g = torch.Generator().manual_seed(C.RANDOM_SEED + l)
        perm = torch.randperm(X.shape[0], generator=g)
        X, Y = X[perm], Y[perm]
        n_val = int(C.VAL_FRAC * X.shape[0])
        Xv, Yv = X[:n_val], Y[:n_val]

        W = torch.load(C.W_DIR / f"W_layer_{l}.pt").to(C.DEVICE)
        m = eval_W(W, Xv, Yv)
        m["layer"] = l
        results.append(m)

        print(
            f"layer {l:>2}  "
            f"MSE(Wx,y)={m['mse']:.4e}  "
            f"cos={m['cos']:.4f}  "
            f"MSE(x,y)={m['mse_identity']:.4e}  "
            f"ratio={m['mse_ratio_vs_identity']:.4f}"
        )

    with open(C.LOGS_DIR / "eval.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()