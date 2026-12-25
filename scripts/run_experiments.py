"""
Validasi model dan uji fitur dari awal. GPU NVIDIA dipakai otomatis bila tersedia
(lihat use_gpu di src/modeling/tabular_models.py untuk membaginya dengan prosesor).

Semuanya          : python scripts/run_experiments.py
Satu bagian saja  : python scripts/run_experiments.py --only CatBoost

Jaringan saraf dan model gabungan selalu dihitung ulang, karena bergantung pada model lain.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.modeling import experiments
from src.modeling.tabular_models import TABULAR_MODELS, describe_devices

PARTS = (*TABULAR_MODELS, experiments.FAMILY_RIDGE, "ablation")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--only", nargs="+", choices=PARTS, default=PARTS)
    parts = parser.parse_args().only

    print(describe_devices(), flush=True)
    builder, _ = experiments.load_builder()
    for name in parts:
        if name != "ablation":
            experiments.validate_model(builder, name, force=True)

    scores, settings = experiments.run_cross_validation(builder, force=True)
    print(scores.round(4).to_string(), settings, sep="\n", flush=True)
    if "ablation" in parts:
        print(experiments.run_ablation(builder, force=True).round(4).to_string())
        print(experiments.run_holiday_ablation(builder, force=True).to_string())


if __name__ == "__main__":
    main()
