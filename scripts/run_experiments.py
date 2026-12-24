"""
Validasi model dan uji fitur dari awal. GPU NVIDIA dipakai otomatis bila tersedia.

Semuanya          : python scripts/run_experiments.py
Satu bagian saja  : python scripts/run_experiments.py --only CatBoost
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.modeling import experiments
from src.modeling.ensemble import FAMILY_MODEL
from src.modeling.tabular_models import TABULAR_MODELS, use_gpu

PARTS = (*TABULAR_MODELS, FAMILY_MODEL, "ablation")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--only", nargs="+", choices=PARTS, default=PARTS)
    parts = parser.parse_args().only

    print("Perangkat:", "GPU" if use_gpu() else "prosesor", flush=True)
    builder, _ = experiments.load_builder()
    for name in parts:
        if name != "ablation":
            experiments.validate_model(builder, name, force=True)

    scores, settings = experiments.run_cross_validation(builder, force=True)
    print(scores.round(4).to_string(), settings, sep="\n", flush=True)
    if "ablation" in parts:
        rounds = settings["XGBoost"]
        print(experiments.run_ablation(builder, rounds, force=True).round(4).to_string())
        print(experiments.run_holiday_ablation(builder, rounds, force=True).to_string())


if __name__ == "__main__":
    main()
