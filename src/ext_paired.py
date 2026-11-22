"""Paired patient-level bootstrap of AUROC differences for the key comparisons of the extension."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.extension import ext_dir, load_all

COMPARISONS = [  # (test set, model 1, model 2): difference = AUROC(model 1) - AUROC(model 2)
    ("B", "B_gru", "B_lgbm"), ("B", "B_cnn", "B_lgbm"), ("B", "B_mlp", "B_lgbm"),
    ("B", "N_lgbm", "B_lgbm"), ("B", "N_gru", "B_lgbm"),
    ("N", "N_gru", "N_lgbm"), ("N", "N_cnn", "N_lgbm"), ("N", "N_lgbm", "map"),
    ("N_gris", "N_gru", "N_lgbm"), ("N_gris", "N_cnn", "N_lgbm"), ("N_gris", "N_lgbm", "B_lgbm"),
    ("N_gris", "N_lgbm", "map"),
]


def paired(cfg, n_boot=1000):
    N, _, sets = load_all(cfg)
    P = pd.read_parquet(ext_dir(cfg) / "preds_ext.parquet")
    rows = []
    for test, m1, m2 in COMPARISONS:
        d = P.loc[sets[(test, "test")]].reset_index(drop=True)
        groups = [g.index.to_numpy() for _, g in d.groupby("caseid")]
        y, a, b = d.label.to_numpy(), d[m1].to_numpy(), d[m2].to_numpy()
        rng = np.random.default_rng(cfg["seed"])
        diffs = []
        for _ in range(n_boot):
            idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            if y[idx].min() == y[idx].max():
                continue
            diffs.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
        diffs = np.array(diffs)
        rows.append({"test": test, "modelo_1": m1, "modelo_2": m2,
                     "diff_auroc": roc_auc_score(y, a) - roc_auc_score(y, b),
                     "lo": np.percentile(diffs, 2.5), "hi": np.percentile(diffs, 97.5),
                     "p_diff_le_0": float((diffs <= 0).mean())})
    out = pd.DataFrame(rows)
    out.to_csv(ext_dir(cfg) / "paired_differences.csv", index=False)
    return out


if __name__ == "__main__":
    from src.config import load_config
    print(paired(load_config()).round(3).to_string())
