"""Estimation non invasive du lactate par transfer learning (IFT-7030, équipe 11)."""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    """Charge configs/default.yaml (ou un autre fichier) et résout les chemins depuis la racine du repo."""
    path = Path(path) if path else REPO_ROOT / "configs" / "default.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key, value in cfg["paths"].items():
        p = Path(value)
        cfg["paths"][key] = p if p.is_absolute() else REPO_ROOT / p
    return cfg
