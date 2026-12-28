"""Send the big blocks of a response only when they changed.

By Year 3 one draft pick was ~29 MB of JSON and any offseason click ~12 MB, nearly all of it
the same awards, development report, World Juniors and prospect board the page already had.

* ``slim_rows`` writes a prospect that is on the public board as "row N of the board, plus
  what differs".
* ``render`` hashes each big section. The page sends back the hashes it holds (``X-Have``);
  a section it already has goes out as its hash only. ``fillSections`` in the frontend's
  api.js puts everything back before any screen sees the response.
"""

from __future__ import annotations

import contextvars
import hashlib
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

STATE_SECTIONS = (
    "salary_cap", "storyline_events", "draft_combine", "development_report", "wjc_tournament",
    "awards", "next_season", "retirements", "retired_players_archive", "draft_lottery",
    "injury_history", "roster", "transactions", "trade_history", "board_of_governors",
    "playoffs", "calendar", "schedule", "narrative_universe", "team_directory",
)
MIN_SECTION = 24_000
CHUNK = 16

client_have: "contextvars.ContextVar[Optional[frozenset]]" = contextvars.ContextVar("client_have", default=None)
client_compact: "contextvars.ContextVar[bool]" = contextvars.ContextVar("client_compact", default=False)

# Rows nobody lists from these two blocks: identities only, not a full scouting file each.
_ROW_HEAVY = ("chapter_profile", "rating_groups", "rating_history", "chemistry_profile", "attr",
              "development_history", "development_ledger", "development_profile", "career_seasons")
_EXECUTION_KEEP = ("history_record", "moved_assets", "cap_impact", "headline", "trade_id", "accepted",
                   "fairness_gap", "retained_salary", "roster_moves", "moved_players")


def note_request(headers: Any) -> None:
    client_compact.set(str(headers.get("x-compact") or "").strip() == "1")
    raw = str(headers.get("x-have") or "")
    client_have.set(frozenset(x for x in raw.split(",") if x) if raw else frozenset())


def slim_state(state: Any) -> Any:
    """State without the parts no screen reads. The input is not changed."""
    if not isinstance(state, dict):
        return state
    out = dict(state)
    cap = out.get("salary_cap")
    if isinstance(cap, dict):
        cap = dict(cap)
        for key in ("expired_rfas", "expired_ufas"):
            rows = cap.get(key)
            if isinstance(rows, list):
                cap[key] = [
                    {k: v for k, v in r.items() if k not in _ROW_HEAVY} if isinstance(r, dict) else r for r in rows
                ]
        out["salary_cap"] = cap
    events = out.get("storyline_events")
    if isinstance(events, list):
        out["storyline_events"] = [
            {**e, "execution": {k: e["execution"][k] for k in _EXECUTION_KEEP if k in e["execution"]}}
            if isinstance(e, dict) and isinstance(e.get("execution"), dict) else e
            for e in events
        ]
    return out


def _row_key(row: Any) -> str:
    if not isinstance(row, dict):
        return ""
    return str(row.get("key") or row.get("prospect_id") or row.get("selected_prospect_id") or "")


def slim_rows(rows: List[Any], base: List[Any], index: Dict[str, int]) -> List[Any]:
    out: List[Any] = []
    for row in rows:
        at = index.get(_row_key(row))
        if at is None:
            out.append(row)
            continue
        ref = base[at]
        lite = {k: v for k, v in row.items() if k not in ref or (ref[k] is not v and ref[k] != v)}
        gone = [k for k in ref if k not in row]
        lite["_b"] = at
        if gone:
            lite["_x"] = gone
        out.append(lite)
    return out


def _pick_no(row: Any) -> int:
    try:
        return int(row.get("overall_pick") or 0)
    except (TypeError, ValueError):
        return 0


def ref_picks(node: Any, picks: List[Any], index: Dict[int, int], depth: int = 4) -> Any:
    """Copies of a completed pick (recaps, "sim to my pick" results) become "pick N, plus what differs"."""
    if depth < 0:
        return node
    if isinstance(node, list):
        return [ref_picks(x, picks, index, depth - 1) for x in node]
    if not isinstance(node, dict):
        return node
    at = index.get(_pick_no(node)) if "dossier" in node or "chapter_profile" in node else None
    if at is None:
        return {k: ref_picks(v, picks, index, depth - 1) if isinstance(v, (dict, list)) else v for k, v in node.items()}
    ref = picks[at]
    lite = {k: v for k, v in node.items() if k not in ref or (ref[k] is not v and ref[k] != v)}
    gone = [k for k in ref if k not in node]
    lite["_p"] = at
    if gone:
        lite["_x"] = gone
    return lite


def slim_picks(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Point every repeat of a drafted player's file at the one in ``draft.completed_picks``."""
    draft = payload.get("draft")
    picks = draft.get("completed_picks") if isinstance(draft, dict) else None
    if not isinstance(picks, list) or not picks:
        return payload
    index = {_pick_no(p): i for i, p in enumerate(picks) if isinstance(p, dict) and _pick_no(p)}
    out, draft = dict(payload), dict(draft)
    for holder in (draft, out):
        for key in ("draft_recap", "recap", "round_recaps", "simulated_picks", "pick_result", "batch_summary"):
            if isinstance(holder.get(key), (dict, list)):
                holder[key] = ref_picks(holder[key], picks, index)
    out["draft"] = draft
    return out


def slim_draft(draft: Any) -> Any:
    if not isinstance(draft, dict):
        return draft
    base = draft.get("public_draft_board")
    if not isinstance(base, list) or not base or not all(isinstance(r, dict) for r in base):
        return draft
    index = {_row_key(r): i for i, r in enumerate(base) if _row_key(r)}
    out = dict(draft)
    for key in ("available_prospects", "team_board", "completed_picks"):
        if isinstance(out.get(key), list) and out[key]:
            out[key] = slim_rows(out[key], base, index)
    return out


_TOKEN = re.compile(rb'"@@sec:(\d+)@@"')


def render(payload: Dict[str, Any], dumps: Callable[[Any], bytes], have: Optional[frozenset]) -> bytes:
    """JSON bytes for ``payload`` with known sections left out."""
    if have is None:
        return dumps(payload)
    parts: List[bytes] = []
    sent: List[Tuple[List[Any], str]] = []
    held: List[Tuple[List[Any], str]] = []
    out = dict(payload)

    def section(value: Any, path: List[Any]) -> Tuple[bool, Any]:
        raw = dumps(value)
        if len(raw) < MIN_SECTION:
            parts.append(raw)
            return False, f"@@sec:{len(parts) - 1}@@"
        tag = hashlib.blake2b(raw, digest_size=6).hexdigest()
        if tag in have:
            held.append((path, tag))
            return True, None
        sent.append((path, tag))
        parts.append(raw)
        return False, f"@@sec:{len(parts) - 1}@@"

    state = out.get("state")
    if isinstance(state, dict):
        state = dict(state)
        for key in STATE_SECTIONS:
            if isinstance(state.get(key), (dict, list)) and state[key]:
                known, token = section(state[key], ["state", key])
                state[key] = token
        out["state"] = state
    draft = out.get("draft")
    if isinstance(draft, dict):
        draft = dict(draft)
        if isinstance(draft.get("public_draft_board"), list):
            _, draft["public_draft_board"] = section(draft["public_draft_board"], ["draft", "public_draft_board"])
        picks = draft.get("completed_picks")
        if isinstance(picks, list) and len(picks) > CHUNK:
            chunks = []
            for i in range(0, len(picks), CHUNK):
                _, token = section(picks[i:i + CHUNK], ["draft", "completed_picks", i // CHUNK])
                chunks.append(token)
            draft["completed_picks"] = chunks
            out["_chunked"] = [["draft", "completed_picks"]]
        out["draft"] = draft
    if sent:
        out["_sent"] = sent
    if held:
        out["_held"] = held
    body = dumps(out)
    return _TOKEN.sub(lambda m: parts[int(m.group(1))], body)
