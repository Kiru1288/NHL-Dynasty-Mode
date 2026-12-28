"""PuckLLM: a local language model (via Ollama) on top of PuckGPT's save readers.

The model never answers from its own knowledge. It reads the question, calls tools
that run the game's own deterministic lookups (the classic PuckGPT engine and a
player search over the live save), and writes the reply from what comes back.

If Ollama isn't running, the model isn't pulled, or anything fails, ``answer``
returns None and the classic engine answers instead.

Config (env vars override the saved settings):
  PUCKGPT_LLM=0|1            turn the model off/on
  PUCKGPT_MODEL=qwen2.5:7b   any Ollama model that supports tool calling
  PUCKGPT_OLLAMA_URL=http://127.0.0.1:11434
"""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

DEFAULT_MODEL = "qwen2.5:7b"
DEFAULT_URL = "http://127.0.0.1:11434"
MAX_TOOL_ROUNDS = 3
REQUEST_TIMEOUT_S = 75.0
HISTORY_TURNS = 3
KEEP_ALIVE = "45m"
# Speed: a 4k window is plenty (tool results are trimmed), and replies are short.
# One context size for every call: Ollama reloads the whole model whenever num_ctx changes,
# which cost ~3-5 s each time the grounded and tool-routing paths alternated.
NUM_CTX = 4096
GEN_OPTIONS = {"temperature": 0.3, "num_ctx": NUM_CTX, "num_predict": 360, "top_k": 30}
FAST_MODEL = "qwen2.5:3b"
MODEL_CHOICES = [
    {"model": "qwen2.5:3b", "label": "Turbo", "size_gb": 1.9, "blurb": "About 2-3x faster. Great for quick lookups."},
    {"model": "qwen2.5:7b", "label": "Smart", "size_gb": 4.7, "blurb": "Sharper reasoning on trades and 'why' questions."},
]

_CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache", "llm.json")
_LOCK = threading.Lock()
_STATUS: Dict[str, Any] = {"checked_at": 0.0, "value": None}


# --------------------------------------------------------------------------- config
def _saved() -> Dict[str, Any]:
    try:
        with open(_CFG_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def config() -> Dict[str, Any]:
    saved = _saved()
    env_on = os.environ.get("PUCKGPT_LLM")
    enabled = saved.get("enabled", True) if env_on is None else env_on.strip().lower() not in ("0", "false", "off", "no")
    return {
        "enabled": bool(enabled),
        "model": os.environ.get("PUCKGPT_MODEL") or saved.get("model") or DEFAULT_MODEL,
        "url": (os.environ.get("PUCKGPT_OLLAMA_URL") or saved.get("url") or DEFAULT_URL).rstrip("/"),
    }


def save_config(enabled: Optional[bool] = None, model: Optional[str] = None) -> Dict[str, Any]:
    data = _saved()
    if enabled is not None:
        data["enabled"] = bool(enabled)
    if model:
        data["model"] = str(model).strip()
    try:
        os.makedirs(os.path.dirname(_CFG_PATH), exist_ok=True)
        with open(_CFG_PATH, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
    except Exception:
        log.debug("puckllm config save failed", exc_info=True)
    _STATUS["checked_at"] = 0.0
    return status(force=True)


# --------------------------------------------------------------------------- ollama
def _local_port_closed(url: str) -> bool:
    """True when ``url`` is on this machine and nothing listens there.

    Windows retries a refused loopback connection for about two seconds, so asking for the
    status without Ollama running stalled the screen. A live local server answers at once."""
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    if host not in ("127.0.0.1", "localhost", "::1"):
        return False
    port = parts.port or (443 if parts.scheme == "https" else 80)
    for addr in (("127.0.0.1", "::1") if host == "localhost" else (host,)):
        try:
            with socket.create_connection((addr, port), timeout=0.25):
                return False
        except OSError:
            continue
    return True


def _http(url: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 5.0) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST" if data else "GET")
    # Ollama is local: never route it through a system proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8") or "{}")


def status(force: bool = False) -> Dict[str, Any]:
    """Is the local model usable? Cached for 30s so asking stays fast."""
    cfg = config()
    now = time.time()
    with _LOCK:
        cached = _STATUS.get("value")
        if not force and cached and now - _STATUS["checked_at"] < 30 and cached.get("model") == cfg["model"]:
            return dict(cached)
    out: Dict[str, Any] = {"enabled": cfg["enabled"], "model": cfg["model"], "ready": False, "reason": "", "ollama": False}
    pull = pull_progress()
    out["pull"] = pull
    out["choices"] = MODEL_CHOICES
    if not cfg["enabled"]:
        out["reason"] = "Turned off — PuckGPT is using the classic engine."
    else:
        try:
            if _local_port_closed(cfg["url"]):
                raise ConnectionError("Ollama is not listening")
            tags = _http(f"{cfg['url']}/api/tags", timeout=2.5)
            out["ollama"] = True
            names = [str(m.get("name") or m.get("model") or "") for m in tags.get("models") or []]
            want = cfg["model"]
            base = want if ":" in want else f"{want}:latest"
            out["installed"] = names[:12]
            if any(n == want or n == base for n in names):
                out["ready"] = True
            else:
                out["reason"] = f"Ollama is running. Download the {want} model to turn the AI on."
                out["installed"] = names[:12]
        except Exception:
            out["reason"] = "Ollama isn't installed or running on the machine that runs the game's server. Install it from ollama.com, open it, then come back here."
    with _LOCK:
        _STATUS["checked_at"] = now
        _STATUS["value"] = dict(out)
    return out


# --------------------------------------------------------------------------- one-click model download
_PULL: Dict[str, Any] = {"state": "idle", "model": "", "completed": 0, "total": 0, "status": "", "error": ""}
_PULL_LOCK = threading.Lock()


def pull_progress() -> Dict[str, Any]:
    with _PULL_LOCK:
        out = dict(_PULL)
    total = float(out.get("total") or 0)
    out["percent"] = round(100.0 * float(out.get("completed") or 0) / total, 1) if total > 0 else None
    return out


def _pull_worker(cfg: Dict[str, Any]) -> None:
    def _set(**kw: Any) -> None:
        with _PULL_LOCK:
            _PULL.update(kw)

    try:
        req = urllib.request.Request(
            f"{cfg['url']}/api/pull",
            data=json.dumps({"model": cfg["model"], "name": cfg["model"], "stream": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=60 * 60) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "ignore").strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                if ev.get("error"):
                    _set(state="error", error=str(ev["error"]))
                    return
                upd: Dict[str, Any] = {"status": str(ev.get("status") or "")}
                if ev.get("total"):
                    upd["total"] = int(ev.get("total") or 0)
                    upd["completed"] = int(ev.get("completed") or 0)
                _set(**upd)
                if str(ev.get("status") or "").lower() == "success":
                    break
        _set(state="done", status="success")
    except Exception as exc:
        _set(state="error", error=f"Download failed: {exc}")
    finally:
        _STATUS["checked_at"] = 0.0


def start_pull() -> Dict[str, Any]:
    """Ask the local Ollama to download the configured model, in the background."""
    cfg = config()
    with _PULL_LOCK:
        if _PULL.get("state") == "pulling":
            return pull_progress()
        _PULL.update({"state": "pulling", "model": cfg["model"], "completed": 0, "total": 0, "status": "starting", "error": ""})
    threading.Thread(target=_pull_worker, args=(cfg,), daemon=True, name="puckllm-pull").start()
    return pull_progress()


def _chat(cfg: Dict[str, Any], messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], timeout: float) -> Dict[str, Any]:
    payload = {
        "model": cfg["model"],
        "messages": messages,
        "tools": tools,
        "stream": False,
        "keep_alive": KEEP_ALIVE,
        "options": GEN_OPTIONS,
    }
    return _http(f"{cfg['url']}/api/chat", payload, timeout=timeout)


def _chat_stream(cfg: Dict[str, Any], messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], timeout: float, options: Optional[Dict[str, Any]] = None):
    """Yield Ollama /api/chat chunks as they arrive."""
    payload = {
        "model": cfg["model"],
        "messages": messages,
        "stream": True,
        "keep_alive": KEEP_ALIVE,
        "options": options or GEN_OPTIONS,
    }
    if tools:
        payload["tools"] = tools
    req = urllib.request.Request(f"{cfg['url']}/api/chat", data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue


_WARM: Dict[str, Any] = {"model": "", "at": 0.0}


def warm() -> Dict[str, Any]:
    """Load the model into memory in the background so the first answer doesn't pay for it."""
    st = status()
    if not st.get("ready"):
        return {"warming": False, "reason": st.get("reason")}
    cfg = config()
    now = time.time()
    if _WARM.get("model") == cfg["model"] and now - float(_WARM.get("at") or 0) < 120:
        return {"warming": False, "warm": True}
    _WARM.update({"model": cfg["model"], "at": now})

    def _go() -> None:
        try:
            _http(f"{cfg['url']}/api/generate", {"model": cfg["model"], "prompt": "", "keep_alive": KEEP_ALIVE,
                                                 "options": {"num_ctx": NUM_CTX}}, timeout=180)
        except Exception:
            log.debug("puckllm warm failed", exc_info=True)

    threading.Thread(target=_go, daemon=True, name="puckllm-warm").start()
    return {"warming": True}


# --------------------------------------------------------------------------- tools
TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "game_lookup",
            "description": (
                "Run one plain, specific question against the save's own stat engine and get the exact answer, "
                "tables and analysis. Use short, direct questions. Works for: player profiles and contracts "
                "('Tell me about Connor McDavid', 'McDavid contract'), comparisons ('Compare X and Y'), season and "
                "career leaders ('Most goals this season', 'Most points all time'), standings, team form "
                "('How is my team doing?', 'Why are we losing?'), lines and fits ('Who fits my 2nd pair?'), "
                "trade targets and advice ('Best trade targets', 'Should I trade X?'), goalies ('Which goalie should start?'), "
                "prospects, draft history, awards, Cup winners, Hall of Fame, streaks and records "
                "('Longest win streak'), injuries, transactions, games on a date, team needs, sell candidates. "
                "Call it several times for multi-part questions."
            ),
            "parameters": {
                "type": "object",
                "properties": {"question": {"type": "string", "description": "One short, specific question in English."}},
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_players",
            "description": (
                "Filter and sort players in the live save. Use for custom lists the lookup can't phrase, "
                "e.g. 'young left-shot defencemen under 23 with 80+ potential', 'cheapest 20-goal scorers', "
                "'free agent goalies'. Returns name, team, level, age, pos, OVR, POT, season stats and contract."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "position": {"type": "string", "description": "C, LW, RW, F (any forward), D, G, or empty for all"},
                    "team": {"type": "string", "description": "Team abbreviation, 'mine' for the user's team, 'FA' for free agents, or empty"},
                    "level": {"type": "string", "description": "NHL, AHL, ECHL, Prospect, FA, or empty for NHL"},
                    "shoots": {"type": "string", "description": "L or R, or empty"},
                    "min_age": {"type": "integer"},
                    "max_age": {"type": "integer"},
                    "min_ovr": {"type": "number"},
                    "min_pot": {"type": "number"},
                    "max_cap_hit_m": {"type": "number", "description": "Max cap hit in millions"},
                    "min_gp": {"type": "integer"},
                    "sort_by": {
                        "type": "string",
                        "description": "ovr, pot, pts, g, a, plus_minus, sv_pct, w, so, age, cap_hit_m, toi_pg, hit, blk, ppp",
                    },
                    "ascending": {"type": "boolean"},
                    "limit": {"type": "integer", "description": "Max rows, default 10, max 25"},
                },
            },
        },
    },
]

_FORWARDS = {"C", "LW", "RW", "F"}


def _num(v: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _search_players(view: Any, args: Dict[str, Any]) -> Dict[str, Any]:
    pos = str(args.get("position") or "").upper().strip()
    team = str(args.get("team") or "").strip()
    level = str(args.get("level") or "").strip()
    shoots = str(args.get("shoots") or "").upper().strip()[:1]
    if team.upper() == "FA":
        level = "FA"
    level = level or ("" if team.upper() == "MINE" else "NHL")
    tid = ""
    if team and team.upper() not in ("FA", "MINE"):
        t_up = team.upper()
        for k, meta in view.team_meta.items():
            if t_up in (str(meta.get("abbr", "")).upper(), str(meta.get("name", "")).upper(), str(meta.get("nickname", "")).upper(), str(meta.get("city", "")).upper()):
                tid = k
                break
        if not tid:
            return {"error": f"No team matches '{team}'."}
    elif team.upper() == "MINE":
        tid = view.user_tid
    rows = []
    for r in view.rows():
        if tid and r.get("team_id") != tid:
            continue
        if level and str(r.get("level") or "").upper() != level.upper():
            continue
        rp = str(r.get("pos") or "").upper()
        if pos == "F" and rp not in _FORWARDS:
            continue
        if pos and pos != "F" and rp != pos:
            continue
        if shoots and str(r.get("shoots") or "").upper()[:1] != shoots:
            continue
        age = int(r.get("age") or 0)
        if args.get("min_age") is not None and age < int(args["min_age"]):
            continue
        if args.get("max_age") is not None and age > int(args["max_age"]):
            continue
        if args.get("min_ovr") is not None and float(r.get("ovr") or 0) < float(args["min_ovr"]):
            continue
        if args.get("min_pot") is not None and float(r.get("pot") or 0) < float(args["min_pot"]):
            continue
        cap = float((r.get("contract") or {}).get("cap_hit_m") or 0)
        if args.get("max_cap_hit_m") is not None and cap > float(args["max_cap_hit_m"]):
            continue
        if args.get("min_gp") is not None and int(r.get("gp") or 0) < int(args["min_gp"]):
            continue
        rows.append(r)
    key = str(args.get("sort_by") or "ovr").lower()

    def _sort_val(r: Dict[str, Any]) -> float:
        if key == "cap_hit_m":
            return float((r.get("contract") or {}).get("cap_hit_m") or 0)
        v = _num(r.get(key))
        return v if v is not None else float("-inf")

    rows.sort(key=_sort_val, reverse=not bool(args.get("ascending")))
    limit = max(1, min(25, int(args.get("limit") or 10)))
    out = []
    for r in rows[:limit]:
        c = r.get("contract") or {}
        row = {
            "id": r.get("id"), "name": r.get("name"), "team": r.get("team") or r.get("level"), "level": r.get("level"),
            "pos": r.get("pos"), "shoots": r.get("shoots"), "age": r.get("age"), "ovr": r.get("ovr"), "pot": r.get("pot"),
            "gp": r.get("gp"), "cap_hit_m": c.get("cap_hit_m"), "years_left": c.get("years_left"),
        }
        if str(r.get("pos")) == "G":
            row.update({"w": r.get("w"), "sv_pct": r.get("sv_pct"), "so": r.get("so")})
        else:
            row.update({"g": r.get("g"), "a": r.get("a"), "pts": r.get("pts"), "plus_minus": r.get("plus_minus"), "toi_pg": r.get("toi_pg")})
        if r.get("injured"):
            row["injured"] = True
        out.append(row)
    return {"matches": len(rows), "players": out}


def _compact_lookup(res: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in ("say", "answer"):
        if res.get(k):
            out[k] = str(res[k])[:900]
    if res.get("analysis"):
        out["analysis"] = [str(x)[:300] for x in list(res["analysis"])[:8]]
    tbl = res.get("table")
    if isinstance(tbl, dict) and tbl.get("rows"):
        cols = list(tbl.get("cols") or [])
        out["table"] = {"cols": cols, "rows": [[c if not isinstance(c, dict) else c.get("label") or c.get("text") or c.get("value") for c in row] for row in list(tbl["rows"])[:15]]}
    if isinstance(res.get("sections"), list):
        out["sections"] = [{"q": s.get("q"), "say": str(s.get("say") or "")[:500], "analysis": list(s.get("analysis") or [])[:4]} for s in res["sections"][:4]]
    if isinstance(res.get("clarify"), list) and res["clarify"] and not out.get("say"):
        out["needs_clarifying"] = [c.get("query") for c in res["clarify"][:4]]
    intent = (res.get("interpretation") or {}).get("intent")
    if intent:
        out["read_as"] = intent
    return out


# --------------------------------------------------------------------------- prompt
def _system_prompt(view: Any) -> str:
    meta = view.team_meta.get(view.user_tid, {})
    team = meta.get("name") or meta.get("abbr") or "their team"
    record = ""
    try:
        for row in view.standings():
            if str(row.get("team_id") or row.get("id") or "") == view.user_tid:
                record = f" Record: {row.get('w', 0)}-{row.get('l', 0)}-{row.get('otl', 0)}, {row.get('pts', 0)} pts."
                break
    except Exception:
        pass
    phase = str(getattr(view.session, "phase", "") or "")
    return (
        f"You are PuckGPT (nickname Pucky), the hockey assistant inside an NHL franchise simulation. "
        f"The user is the GM of the {team} ({meta.get('abbr', '')}). Season {view.season}, phase: {phase}.{record}\n"
        "Rules:\n"
        "- This is a simulated league. Real-world knowledge about players, teams or results is WRONG here. "
        "Every fact, stat, rating, contract or result must come from a tool call in this conversation.\n"
        "- Always call a tool before answering anything about the save. For multi-part questions, call tools for each part.\n"
        "- Prefer game_lookup with the user's own words (it knows prospects, leaders, lines, trades, contracts). "
        "Use search_players only for custom filters. 'Prospects' means young players in the system (level Prospect, AHL or junior), never free agents.\n"
        "- Plain text only: no markdown, no ** or #. Use '• ' for bullets.\n"
        "- Never mention tools, lookups, game_lookup or search_players to the user. If the save doesn't have it, say what it does track instead.\n"
        "- Answer exactly what was asked (a period, a season, a player). Never swap in a different stat and present it as the answer.\n"
        "- If the tools don't have it, say so plainly. Never guess numbers.\n"
        "- 'We', 'us', 'my team' mean the user's team. Follow-ups ('him', 'that guy', 'what about D?') refer to earlier turns.\n"
        "- For opinions (trades, who to start, line changes), give a clear recommendation and back it with 1-3 numbers from the tools.\n"
        "- Reply in the user's language. Keep it tight: 2-6 sentences or a short bullet list, in a friendly hockey-insider voice. "
        "Don't paste whole tables; the app shows the table from your lookups under your reply."
    )


def _parse_text_tool_call(content: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Some small models write the call as JSON text instead of a tool_call."""
    s = (content or "").strip()
    if s.startswith("```"):
        s = s.strip("`").split("\n", 1)[-1]
    if not s.startswith("{") or '"name"' not in s:
        return None
    try:
        obj = json.loads(s[: s.rfind("}") + 1])
    except Exception:
        return None
    name = obj.get("name")
    args = obj.get("arguments") or obj.get("parameters") or {}
    if name in ("game_lookup", "search_players") and isinstance(args, dict):
        return name, args
    return None


# --------------------------------------------------------------------------- main
def answer(session: Any, query: str, ctx: Dict[str, Any], lookup) -> Optional[Dict[str, Any]]:
    """Answer with the local model, or None to fall back to the classic engine.

    ``lookup(session, question) -> dict`` runs the classic engine on one sub-question.
    """
    st = status()
    if not st.get("ready"):
        return None
    cfg = config()
    from .data import live_view

    t0 = time.perf_counter()
    view = live_view(session)
    messages: List[Dict[str, Any]] = [{"role": "system", "content": _system_prompt(view)}]
    for u, a in list(ctx.get("llm_turns") or [])[-HISTORY_TURNS:]:
        messages.append({"role": "user", "content": u})
        messages.append({"role": "assistant", "content": a})
    messages.append({"role": "user", "content": query})

    tables: List[Dict[str, Any]] = []
    followups: List[str] = []
    calls_made: List[str] = []
    deadline = time.monotonic() + REQUEST_TIMEOUT_S
    text = ""
    try:
        for _round in range(MAX_TOOL_ROUNDS + 1):
            left = deadline - time.monotonic()
            if left <= 2:
                break
            resp = _chat(cfg, messages, TOOLS if _round < MAX_TOOL_ROUNDS else [], timeout=left)
            msg = resp.get("message") or {}
            calls = list(msg.get("tool_calls") or [])
            if not calls:
                parsed = _parse_text_tool_call(str(msg.get("content") or ""))
                if parsed:
                    calls = [{"function": {"name": parsed[0], "arguments": parsed[1]}}]
                    msg = {"role": "assistant", "content": "", "tool_calls": calls}
            if not calls:
                text = str(msg.get("content") or "").strip()
                break
            messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
            for call in calls[:4]:
                fn = call.get("function") or {}
                name = str(fn.get("name") or "")
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {"question": args}
                try:
                    if name == "game_lookup":
                        sub = str(args.get("question") or "").strip()
                        calls_made.append(sub)
                        res = lookup(session, sub) or {}
                        tbl = res.get("table")
                        if isinstance(tbl, dict) and tbl.get("rows"):
                            tables.append(tbl)
                        followups.extend([f for f in res.get("followups") or [] if isinstance(f, str)])
                        result = _compact_lookup(res)
                    elif name == "search_players":
                        calls_made.append("search players")
                        result = _search_players(view, args)
                        pl = result.get("players") or []
                        if pl:
                            tables.append(_players_table(pl))
                    else:
                        result = {"error": f"Unknown tool {name}"}
                except Exception as exc:
                    log.exception("puckllm tool %s failed", name)
                    result = {"error": f"Lookup failed: {exc.__class__.__name__}"}
                messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result, default=str)[:6000]})
    except (urllib.error.URLError, TimeoutError, OSError):
        log.info("puckllm: model call failed, using classic engine", exc_info=True)
        _STATUS["checked_at"] = 0.0
        return None
    except Exception:
        log.exception("puckllm failed")
        return None

    if not text or not calls_made:
        # A reply with no lookup is ungrounded in this save; let the classic engine answer.
        if text and not calls_made and len(text) < 220 and not any(ch.isdigit() for ch in text):
            pass  # small talk with no numbers is fine
        else:
            return None

    turns = list(ctx.get("llm_turns") or [])
    turns.append((query, text))
    ctx["llm_turns"] = turns[-HISTORY_TURNS:]
    out: Dict[str, Any] = {
        "say": text,
        "answer": text,
        "analysis": [],
        "interpretation": {
            "intent": "llm", "confidence": 1.0, "band": "high", "rewritten": query, "slots": {},
            "lookups": calls_made[:6],
        },
        "llm": {"model": cfg["model"], "lookups": calls_made[:6]},
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
    }
    if tables:
        out["table"] = tables[0]
    seen = set()
    out["followups"] = [f for f in followups if not (f in seen or seen.add(f))][:4]
    return out


def _players_table(players: List[Dict[str, Any]]) -> Dict[str, Any]:
    goalie = all(str(p.get("pos")) == "G" for p in players)
    if goalie:
        cols = ["Player", "Team", "Age", "OVR", "POT", "W", "SV%", "Cap"]
        rows = [[p.get("name"), p.get("team"), p.get("age"), p.get("ovr"), p.get("pot"),
                 p.get("w"), p.get("sv_pct"), f"${p.get('cap_hit_m') or 0:.2f}M"] for p in players]
    else:
        cols = ["Player", "Team", "Pos", "Age", "OVR", "POT", "P", "Cap"]
        rows = [[p.get("name"), p.get("team"), p.get("pos"), p.get("age"), p.get("ovr"),
                 p.get("pot"), p.get("pts"), f"${p.get('cap_hit_m') or 0:.2f}M"] for p in players]
    return {"cols": cols, "rows": rows, "ids": [str(p.get("id") or "") for p in players]}


# --------------------------------------------------------------------------- streaming
_TAKE_OPTIONS = {"temperature": 0.2, "num_ctx": NUM_CTX, "num_predict": 200, "top_k": 30}


def _strip_md(text: str) -> str:
    return text.replace("**", "").replace("__", "").replace("### ", "").replace("## ", "").replace("# ", "")


def stream(session: Any, query: str, ctx: Dict[str, Any], lookup, grounded: Optional[Dict[str, Any]], t0: float):
    """Yield UI events: {"type": "lookup"}, {"type": "token"}, then {"type": "done"}.

    grounded: the classic engine already understood the question, so its answer goes in
    as the tool result and the model only writes the take: one short call, no tool rounds.
    Otherwise the model routes the question with tools (rounds streamed as they finish).
    """
    cfg = config()
    from .data import live_view

    view = live_view(session)
    messages: List[Dict[str, Any]] = [{"role": "system", "content": _system_prompt(view)}]
    for u, a in list(ctx.get("llm_turns") or [])[-HISTORY_TURNS:]:
        messages.append({"role": "user", "content": u})
        messages.append({"role": "assistant", "content": a})
    messages.append({"role": "user", "content": query})

    tables: List[Dict[str, Any]] = []
    followups: List[str] = []
    calls_made: List[str] = []
    text_parts: List[str] = []
    first_token_ms: Optional[float] = None
    deadline = time.monotonic() + REQUEST_TIMEOUT_S

    def _ms() -> float:
        return round((time.perf_counter() - t0) * 1000, 1)

    if grounded:
        calls_made.append(query)
        messages.append({"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "game_lookup", "arguments": {"question": query}}}]})
        messages.append({"role": "tool", "tool_name": "game_lookup", "content": json.dumps(_compact_lookup(grounded), default=str)[:3500]})
        messages.append({"role": "system", "content": "Write the reply now from that lookup only: 2-4 sentences, plain text. Lead with the answer exactly as the lookup states it (same names and numbers), then one line of insight. Do not list the table rows (the app shows the table) and never add players, numbers or facts that aren't in the lookup. If the lookup says something isn't on record, say that plainly."})
        yield {"type": "lookup", "q": query, "source": "instant"}
        try:
            for ch in _chat_stream(cfg, messages, [], timeout=max(5.0, deadline - time.monotonic()), options=_TAKE_OPTIONS):
                piece = str((ch.get("message") or {}).get("content") or "")
                if piece:
                    if first_token_ms is None:
                        first_token_ms = _ms()
                    piece = _strip_md(piece)
                    text_parts.append(piece)
                    yield {"type": "token", "t": piece}
                if ch.get("done"):
                    break
        except (urllib.error.URLError, TimeoutError, OSError):
            _STATUS["checked_at"] = 0.0
            yield {"type": "done", "result": grounded, "classic_only": True, "elapsed_ms": _ms()}
            return
    else:
        for _round in range(MAX_TOOL_ROUNDS + 1):
            left = deadline - time.monotonic()
            if left <= 2:
                break
            calls: List[Dict[str, Any]] = []
            buf = ""
            holding = None  # undecided until we see the first characters
            content = ""
            try:
                for ch in _chat_stream(cfg, messages, TOOLS if _round < MAX_TOOL_ROUNDS else [], timeout=left):
                    msg = ch.get("message") or {}
                    if msg.get("tool_calls"):
                        calls.extend(msg["tool_calls"])
                    piece = str(msg.get("content") or "")
                    if piece:
                        content += piece
                        if holding is None:
                            buf += piece
                            head = buf.lstrip()
                            if len(head) >= 2 or ch.get("done"):
                                # Nothing streams until the reply is grounded in a lookup.
                                holding = head.startswith("{") or head.startswith("`") or not calls_made
                                if not holding and not calls:
                                    if first_token_ms is None:
                                        first_token_ms = _ms()
                                    out_piece = _strip_md(buf)
                                    text_parts.append(out_piece)
                                    yield {"type": "token", "t": out_piece}
                        elif not holding and not calls:
                            if first_token_ms is None:
                                first_token_ms = _ms()
                            piece = _strip_md(piece)
                            text_parts.append(piece)
                            yield {"type": "token", "t": piece}
                    if ch.get("done"):
                        break
            except (urllib.error.URLError, TimeoutError, OSError):
                _STATUS["checked_at"] = 0.0
                yield {"type": "done", "result": None, "classic_only": True, "elapsed_ms": _ms()}
                return
            if not calls and holding:
                parsed = _parse_text_tool_call(content)
                if parsed:
                    calls = [{"function": {"name": parsed[0], "arguments": parsed[1]}}]
                elif not calls_made and _round == 0 and any(ch.isdigit() for ch in content):
                    # Answered from memory: make it look the facts up instead (once).
                    messages.append({"role": "assistant", "content": content})
                    messages.append({"role": "user", "content": "Don't answer from memory. Call game_lookup first with a short version of my question, then answer only from the result."})
                    continue
                else:
                    text_parts.append(_strip_md(content))
                    yield {"type": "token", "t": _strip_md(content)}
            if not calls:
                break
            if text_parts:
                yield {"type": "reset"}
            text_parts.clear()
            messages.append({"role": "assistant", "content": "", "tool_calls": calls})
            for call in calls[:4]:
                fn = call.get("function") or {}
                name = str(fn.get("name") or "")
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {"question": args}
                try:
                    if name == "game_lookup":
                        sub = str(args.get("question") or "").strip()
                        calls_made.append(sub)
                        yield {"type": "lookup", "q": sub}
                        res = lookup(session, sub) or {}
                        tbl = res.get("table")
                        if isinstance(tbl, dict) and tbl.get("rows"):
                            tables.append(tbl)
                        followups.extend([f for f in res.get("followups") or [] if isinstance(f, str)])
                        result = _compact_lookup(res)
                    elif name == "search_players":
                        calls_made.append("search players")
                        yield {"type": "lookup", "q": "Searching players"}
                        result = _search_players(view, args)
                        pl = result.get("players") or []
                        if pl:
                            tables.append(_players_table(pl))
                    else:
                        result = {"error": f"Unknown tool {name}"}
                except Exception as exc:
                    log.exception("puckllm tool %s failed", name)
                    result = {"error": f"Lookup failed: {exc.__class__.__name__}"}
                messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result, default=str)[:3500]})

    text = "".join(text_parts).strip()
    if text and not calls_made and any(ch.isdigit() for ch in text):
        # Numbers with no lookup behind them are invented: fall back to the classic read.
        yield {"type": "done", "result": None, "classic_only": True, "ungrounded": True, "elapsed_ms": _ms()}
        return
    if not text:
        yield {"type": "done", "result": grounded, "classic_only": True, "elapsed_ms": _ms()}
        return
    turns = list(ctx.get("llm_turns") or [])
    turns.append((query, text))
    ctx["llm_turns"] = turns[-HISTORY_TURNS:]
    seen: set = set()
    out: Dict[str, Any] = {
        "say": text,
        "llm": {"model": cfg["model"], "lookups": calls_made[:6], "grounded": bool(grounded)},
        "followups": [f for f in followups if not (f in seen or seen.add(f))][:4],
        "elapsed_ms": _ms(),
        "first_token_ms": first_token_ms,
    }
    if tables:
        out["table"] = tables[0]
    yield {"type": "done", "result": out, "elapsed_ms": _ms()}
