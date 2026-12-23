"""CLI entry point to run all 6 real-world Elliptic Bitcoin experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from graphshield.config import load_config
from graphshield.experiments import run_elliptic_experiments


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GraphShield Elliptic Bitcoin experiment suite.")
    parser.add_argument("--config", type=str, default="configs/elliptic.yaml")
    parser.add_argument("--quick", action="store_true", help="Faster run with fewer GNN epochs/requests.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    res = run_elliptic_experiments(cfg, quick=args.quick)

    report_path = Path(cfg.get("artifacts_dir", "artifacts/elliptic")) / "elliptic_report.md"
    print("\n" + report_path.read_text(encoding="utf-8"))
    print(f"Saved report & 7 plots under: {cfg.get('artifacts_dir', 'artifacts/elliptic')}")


if __name__ == "__main__":
    main()
