"""Trim Free Agency Wire payloads for the list view.

The board rows carried the full interest breakdown and destination fit for every player
(about 1 KB each, x hundreds of players). The negotiation desk fetches those per player
from /api/franchise/free-agents/{id}, so the list does not need them.
"""
from __future__ import annotations

from typing import Any, Dict

_HEAVY = ("destination_fit", "interest_factors", "decision_trace", "market_trace", "stats_central")
_LIST_KEYS = ("free_agents", "overseas_free_agents", "major_available")


def _slim_row(row: Any) -> Any:
    if not isinstance(row, dict):
        return row
    out = {k: v for k, v in row.items() if k not in _HEAVY and k not in ("playerId",)}
    # The list shows the destination-fit chip: keep its label and score, drop the breakdown.
    fit = row.get("destination_fit")
    if isinstance(fit, dict) and (fit.get("label") or fit.get("score") is not None):
        out["destination_fit"] = {"label": fit.get("label"), "score": fit.get("score")}
    it = out.get("interested_teams")
    if isinstance(it, list) and len(it) > 4:
        out["interested_teams"] = it[:4]
    for k in ("competing_offers", "market_offers"):
        v = out.get(k)
        if isinstance(v, list) and len(v) > 4:
            out[k] = v[:4]
    return out


def slim_fa_payload(payload: Any) -> Any:
    if not isinstance(payload, dict):
        return payload
    out: Dict[str, Any] = dict(payload)
    for k in _LIST_KEYS:
        if isinstance(out.get(k), list):
            out[k] = [_slim_row(r) for r in out[k]]
    mk = out.get("free_agency_market")
    if isinstance(mk, dict):
        mk = dict(mk)
        for k in _LIST_KEYS:
            if isinstance(mk.get(k), list):
                mk[k] = [_slim_row(r) for r in mk[k]]
        out["free_agency_market"] = mk
        # The same ~900 rows were sent twice (market and top level). The client reads the
        # market's list; keep the top-level key only when the market has none.
        if isinstance(mk.get("free_agents"), list) and mk["free_agents"] and isinstance(out.get("free_agents"), list):
            out.pop("free_agents", None)
    return out
