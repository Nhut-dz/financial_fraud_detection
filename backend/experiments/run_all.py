"""Chạy lại toàn bộ thực nghiệm của báo cáo bằng một lệnh.

Từ thư mục backend/:
    python -m experiments.run_all            # toàn bộ (≈ 1 giờ trên CPU 4 luồng)
    python -m experiments.run_all --from evaluate   # chạy tiếp từ một bước
Các bước: prepare → eda → diagrams → train → tune → evaluate → evidence → report
"""
from __future__ import annotations

import argparse
import time

from .common import log

STEPS = ["prepare", "eda", "diagrams", "train", "tune", "evaluate", "evidence", "report"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", choices=STEPS, default="prepare")
    ap.add_argument("--only", choices=STEPS)
    args = ap.parse_args()
    steps = [args.only] if args.only else STEPS[STEPS.index(args.start):]
    t0 = time.time()
    for i, step in enumerate(steps, 1):
        log(f"=== BƯỚC {STEPS.index(step) + 1}/{len(STEPS)}: {step.upper()} ===")
        if step == "prepare":
            from .common import prepare_dataset
            prepare_dataset(force=True)
        elif step == "eda":
            from . import eda
            eda.run()
        elif step == "diagrams":
            from . import diagrams
            diagrams.run()
        elif step == "train":
            from . import train_models
            train_models.run()
        elif step == "tune":
            from . import tune
            tune.run()
        elif step == "evaluate":
            from . import evaluate
            evaluate.run()
        elif step == "evidence":
            from . import evidence
            evidence.run()
            evidence.run_tests()
            evidence.log_figure()
        elif step == "report":
            from . import build_report
            build_report.main()
    log(f"Hoàn tất {len(steps)} bước trong {(time.time() - t0) / 60:.1f} phút")


if __name__ == "__main__":
    main()
