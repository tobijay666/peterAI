"""Usage -> visual style rules for the 3-D mind view (spec Phase 5A).

The server decides how every node looks; the browser only draws. Keeping the
rules here (pure functions, no I/O) means they are unit- and property-tested
in Python:

  * high usage   -> larger, brightly emissive (bloom), fully saturated
  * moderate     -> baseline size and colour
  * low usage    -> smaller, dull, desaturated, semi-transparent
  * fading       -> shrinking toward the prune size, nearly invisible

Values interpolate inside each tier so size changes smoothly.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from core.cognition_config import cognition_config

TIERS = ("high", "moderate", "low", "fading")


def _lerp(a: float, b: float, t: float) -> float:
    t = max(0.0, min(1.0, t))
    return a + (b - a) * t


def tier_for(percentile: float, status: str = "active", cfg: Optional[Dict[str, Any]] = None) -> str:
    v = (cfg or cognition_config())["visual"]
    if status in ("fading", "pruned"):
        return "fading"
    if percentile >= v["tiers"]["high_percentile"]:
        return "high"
    if percentile < v["tiers"]["low_percentile"]:
        return "low"
    return "moderate"


def display_percentile(percentile: Optional[float], n_ranked: int, age_days: Optional[float] = None) -> float:
    """The percentile a node is DRAWN at (pruning keeps using the raw one).

    * Ranks come from tolerant_percentiles: near-equal usage shares one rank (of two
      equally used topics one was drawn at 0 - fading - and the other at 1).
    * A node made in the last three days is drawn at least moderate: new knowledge shows.
    """
    p = 0.5 if percentile is None else float(percentile)
    if int(n_ranked) <= 1:
        p = 0.5
    if age_days is not None and age_days < 3.0:
        p = max(p, 0.5)
    return max(0.0, min(1.0, p))


def tolerant_percentiles(scores: Dict[str, float], rel: float = 0.02) -> Dict[str, float]:
    """Mid-rank percentiles where scores within ``rel`` (relative) of the previous one count
    as one level: 0.6929 and 0.6930 are the same usage, not the bottom and the top. O(n log n)."""
    n = len(scores)
    if n <= 1:
        return {k: 0.5 for k in scores}
    items = sorted(scores.items(), key=lambda kv: kv[1])
    groups: List[List[str]] = []
    prev: Optional[float] = None
    for k, v in items:
        if prev is None or abs(v - prev) > rel * max(abs(v), abs(prev), 1e-9):
            groups.append([])
        groups[-1].append(k)
        prev = v
    out: Dict[str, float] = {}
    below = 0
    for g in groups:
        for k in g:
            out[k] = (below + 0.5 * (len(g) - 1)) / (n - 1)
        below += len(g)
    return out


def visual_style(percentile: float, status: str = "active",
                 cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Map a usage percentile in [0, 1] (and node status) to render parameters.

    Returns {tier, scale, emissive, saturation, opacity}. Monotonic: for an
    active node, scale/emissive/saturation/opacity never decrease as the
    percentile rises.
    """
    c = cfg or cognition_config()
    v = c["visual"]
    p = max(0.0, min(1.0, float(percentile or 0.0)))
    tier = tier_for(p, status, c)
    hi_cut = v["tiers"]["high_percentile"]
    lo_cut = v["tiers"]["low_percentile"]

    if tier == "fading":
        f = v["fading"]
        return {"tier": "fading", "scale": f["scale"], "emissive": f["emissive"],
                "saturation": f["saturation"], "opacity": f["opacity"]}
    if tier == "high":
        h = v["high"]
        t = (p - hi_cut) / max(1e-9, 1.0 - hi_cut)
        return {"tier": "high",
                "scale": round(_lerp(h["scale_min"], h["scale_max"], t), 4),
                "emissive": round(_lerp(h["emissive_min"], h["emissive_max"], t), 4),
                "saturation": h["saturation"], "opacity": h["opacity"]}
    if tier == "low":
        lo = v["low"]
        t = p / max(1e-9, lo_cut)
        return {"tier": "low",
                "scale": round(_lerp(lo["scale_min"], lo["scale_max"], t), 4),
                "emissive": lo["emissive"], "saturation": lo["saturation"],
                "opacity": round(_lerp(lo["opacity_min"], lo["opacity_max"], t), 4)}
    m = v["moderate"]
    return {"tier": "moderate", "scale": m["scale"], "emissive": m["emissive"],
            "saturation": m["saturation"], "opacity": m["opacity"]}
