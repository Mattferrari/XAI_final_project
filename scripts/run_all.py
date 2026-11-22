"""End-to-end pipeline with per-stage flags.

    python scripts/run_all.py --all                 # everything (uses cached data when present)
    python scripts/run_all.py --download --n 800    # only download
    python scripts/run_all.py --dataset --train --xai --xai-eval
    python scripts/run_all.py --ext                 # extension: scenario N + neural models (needs torch)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--n", type=int, default=None, help="number of cases to download")
    ap.add_argument("--dataset", action="store_true")
    ap.add_argument("--checks", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--xai", action="store_true")
    ap.add_argument("--xai-eval", action="store_true")
    ap.add_argument("--horizon", action="store_true", help="optional horizon sweep")
    ap.add_argument("--ext", action="store_true", help="extension: scenario N + neural models + their XAI")
    ap.add_argument("--ext-stage", default="data,train,eval,xai,plots",
                    help="comma-separated subset of data,train,eval,xai,plots for --ext")
    ap.add_argument("--max-cases", type=int, default=None, help="use only the first N downloaded cases")
    ap.add_argument("--n-boot", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(cfg["paths"]["logs"] / "run_all.log", encoding="utf-8")])
    if args.n_boot:
        cfg["evaluation"]["n_bootstrap"] = args.n_boot

    if args.all or args.download:
        from src.download import run
        run(args.n or cfg["data"]["n_cases_full"], cfg)
    if args.all or args.dataset:
        from src.dataset import build_all
        print(json.dumps(build_all(cfg, max_cases=args.max_cases), indent=1))
    if args.all or args.checks:
        from src.plots import labeling_check_figure
        labeling_check_figure(cfg)
    if args.all or args.train:
        from src.train import run_experiments
        run_experiments(cfg)
    if args.all or args.xai:
        from src.xai import run_xai
        run_xai(cfg)
    if args.all or args.xai_eval:
        from src.xai import run_xai_eval
        run_xai_eval(cfg)
    if args.ext:
        stages = args.ext_stage.split(",")
        if "data" in stages:
            from src.dataset import build_natural
            print(json.dumps(build_natural(cfg), indent=1))
        from src import extension
        if "train" in stages:
            extension.train_all(cfg)
        if "eval" in stages:
            extension.evaluate(cfg)
            from src.ext_paired import paired
            paired(cfg)
        if "xai" in stages:
            print(json.dumps(extension.explain(cfg), indent=1))
        if "plots" in stages:
            from src.plots_ext import ext_figures
            ext_figures(cfg)
    if args.horizon:
        from src.train import run_horizon_sweep
        run_horizon_sweep(cfg)


if __name__ == "__main__":
    main()
