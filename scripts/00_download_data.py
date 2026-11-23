"""Télécharge les deux jeux de données dans data/raw/ (à lancer sur Colab, Valeria ou en local).

  python scripts/00_download_data.py            # les deux
  python scripts/00_download_data.py --only kaggle

Kaggle : jeu public, kagglehub le télécharge sans clé dans la plupart des cas. Si une authentification
est demandée, placez ~/.kaggle/kaggle.json (Kaggle > Settings > API) ou copiez les 3 CSV à la main
dans data/raw/kaggle/.
Golden Cheetah : ~165 Mo de parquet depuis Hugging Face (ajto/GoldenCheetah).
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lactate_tl import load_config  # noqa: E402


def download_kaggle(dest: Path):
    import kagglehub

    src = Path(kagglehub.dataset_download("andreazignoli/cycling-la"))
    dest.mkdir(parents=True, exist_ok=True)
    for f in src.rglob("*.csv"):
        shutil.copy2(f, dest / f.name)
    print("Kaggle :", sorted(p.name for p in dest.glob("*.csv")))


def download_gc(dest: Path):
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id="ajto/GoldenCheetah", repo_type="dataset", local_dir=dest,
                      allow_patterns=["*.parquet", "*.md"])
    print("Golden Cheetah :", len(list(dest.rglob("*.parquet"))), "fichiers parquet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["kaggle", "gc"])
    args = ap.parse_args()
    cfg = load_config()
    if args.only in (None, "kaggle"):
        download_kaggle(cfg["paths"]["kaggle_dir"])
    if args.only in (None, "gc"):
        download_gc(cfg["paths"]["gc_dir"])
