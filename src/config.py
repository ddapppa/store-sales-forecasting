"""Satu-satunya tempat mendefinisikan path folder dan konstanta proyek."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"

RAW_FILES = (
    "train.csv", "test.csv", "stores.csv", "oil.csv",
    "holidays_events.csv", "transactions.csv",
)

RANDOM_SEED = 42

# Jumlah hari yang diprediksi sekaligus.
HORIZON = 16

# Hari pertama tiap jendela uji. Holdout (2017-07-31 s.d. 2017-08-15) adalah 16
# hari terakhir data berlabel, dipakai setelah model dipilih dan tidak ikut memilih.
HOLDOUT_ORIGIN = "2017-07-31"
VALIDATION_ORIGINS = ("2017-05-28", "2017-06-13", "2017-06-29", "2017-07-15")

# Gempa 16 April 2016: belanja darurat, bukan pola normal.
EARTHQUAKE_START = "2016-04-16"
EARTHQUAKE_END = "2016-05-15"
