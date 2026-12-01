"""
Psyk-AI-deliK — Mise en forme des mesures pour l'interface
==========================================================
Fonctions pures (aucune dépendance à torch, numpy ou Streamlit), pour pouvoir
être testées sans modèle.

Elles lisent la structure réellement renvoyée par
``PsychedelicWrapper.evaluate_output()`` :

    {"reward_score": float,
     "crs_measured": bool,
     "metrics": {"PEV": {...}, "AE": {...}, "CLMI": {...}, "DTS": {...}, "CRS": {...}}}

Les mesures absentes (AE, CLMI et CRS en mode inférence seule) valent None.
"""

from __future__ import annotations

from typing import Optional

# (groupe dans "metrics", clé de la valeur synthétique)
_METRIC_KEYS = {
    "PEV": ("PEV", "PEV"),
    "DTS": ("DTS", "DTS"),
    "AE": ("AE", "mean_AE"),
    "CLMI": ("CLMI", "mean_CLMI"),
    "CRS": ("CRS", "CRS"),
}


def _as_float(value) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def summarize_metrics(reward_data) -> dict:
    """Extrait les mesures affichables ; None quand une mesure n'est pas disponible."""
    data = reward_data if isinstance(reward_data, dict) else {}
    metrics = data.get("metrics") or {}

    summary = {"reward_score": _as_float(data.get("reward_score"))}
    for name, (group, key) in _METRIC_KEYS.items():
        summary[name] = _as_float((metrics.get(group) or {}).get(key))
    summary["crs_measured"] = bool(data.get("crs_measured", False))
    return summary


def format_value(value: Optional[float], digits: int = 2) -> str:
    """Texte d'affichage : 'n/a' quand la mesure n'existe pas (jamais un faux zéro)."""
    return "n/a" if value is None else f"{value:.{digits}f}"
