"""Central settings so that no other file hard-codes paths or sizes."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DOCUMENTS_DIR = PROJECT_ROOT / "documents"

RANDOM_SEED = 42          # same seed -> same data on every run
N_CUSTOMERS = 3000
N_CAMPAIGNS = 36
CUSTOMERS_PER_CAMPAIGN = 500
