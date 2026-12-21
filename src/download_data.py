"""Download the Kaggle airline passenger satisfaction dataset into data/raw/."""
import shutil
from pathlib import Path

import kagglehub

DATASET = "teejmahal20/airline-passenger-satisfaction"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def main() -> None:
    cache_path = Path(kagglehub.dataset_download(DATASET))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for f in cache_path.iterdir():
        shutil.copy2(f, RAW_DIR / f.name)
    print("Dataset files in", RAW_DIR)
    for f in sorted(RAW_DIR.iterdir()):
        print(" -", f.name)


if __name__ == "__main__":
    main()
