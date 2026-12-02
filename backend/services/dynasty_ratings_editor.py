"""Read and rewrite NHL / AHL rows in dynasty_ratings.txt for the /dynastyRatings page."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from services.dynasty_ratings_parser import (
    DYNASTY_RATINGS_PATH,
    GOALIE_LINE_RE,
    SECTION_RE,
    SKATER_LINE_RE,
    TEAM_HEADER_RE,
    TEAM_NAME_TO_ABBR,
    _parse_level_from_section,
    _parse_name_field,
    normalize_player_name,
)


class SaveBody(BaseModel):
    raw_name: str
    goalie: bool = False
    chapters: Dict[str, Any] = Field(default_factory=dict)


class AddBody(BaseModel):
    name: str
    team: str
    level: str
    group: str = "forward"
    position: str = ""
    chapters: Dict[str, Any] = Field(default_factory=dict)


class SaveItem(BaseModel):
    id: str
    raw_name: str
    goalie: bool = False
    chapters: Dict[str, Any] = Field(default_factory=dict)


class SaveManyBody(BaseModel):
    players: List[SaveItem] = Field(default_factory=list)


_LOCK = threading.Lock()
_FACE_LOCK = threading.Lock()
_FACE_INDEX: Dict[Tuple[str, str], List[Dict[str, str]]] = {}
_FACE_BUILT = 0.0
_FACE_TTL_S = 12 * 3600


def _team_logo_url(abbr: str) -> str:
    code = str(abbr or "").strip().upper()
    if not code:
        return ""
    return f"https://assets.nhle.com/logos/nhl/svg/{code}_light.svg"


def _localized(value: Any) -> str:
    if isinstance(value, dict):
        return str(value.get("default") or next(iter(value.values()), "") or "").strip()
    return str(value or "").strip()


def _add_face(buckets: Dict[Tuple[str, str], List[Dict[str, str]]], team: str, row: Dict[str, Any]) -> None:
    last = normalize_player_name(_localized(row.get("lastName")))
    first = normalize_player_name(_localized(row.get("firstName")))
    url = str(row.get("headshot") or "").strip()
    if not last or not url.startswith("https://assets.nhle.com/"):
        return
    entry = {"first": first, "last": last, "full": f"{first} {last}".strip(), "url": url}
    buckets.setdefault((team, last), []).append(entry)


def _fetch_face_index() -> Dict[Tuple[str, str], List[Dict[str, str]]]:
    from concurrent.futures import ThreadPoolExecutor

    from services.real_nhl_roster_importer import _http_get_json

    abbrs = sorted({str(code).upper() for code in TEAM_NAME_TO_ABBR.values() if code})
    jobs = []
    for abbr in abbrs:
        jobs.append((abbr, f"https://api-web.nhle.com/v1/roster/{abbr}/current"))
        jobs.append((abbr, f"https://api-web.nhle.com/v1/prospects/{abbr}"))

    def grab(job: Tuple[str, str]) -> Tuple[str, Any]:
        abbr, url = job
        try:
            return abbr, _http_get_json(url)
        except Exception:
            return abbr, {}

    buckets: Dict[Tuple[str, str], List[Dict[str, str]]] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for abbr, payload in pool.map(grab, jobs):
            if not isinstance(payload, dict):
                continue
            for key in ("forwards", "defensemen", "goalies"):
                for row in payload.get(key) or []:
                    if isinstance(row, dict):
                        _add_face(buckets, abbr, row)
    return buckets


def _face_index() -> Dict[Tuple[str, str], List[Dict[str, str]]]:
    global _FACE_BUILT
    now = time.time()
    if _FACE_INDEX and now - _FACE_BUILT < _FACE_TTL_S:
        return _FACE_INDEX
    with _FACE_LOCK:
        now = time.time()
        if _FACE_INDEX and now - _FACE_BUILT < _FACE_TTL_S:
            return _FACE_INDEX
        try:
            built = _fetch_face_index()
        except Exception:
            return _FACE_INDEX
        if built:
            _FACE_INDEX.clear()
            _FACE_INDEX.update(built)
            _FACE_BUILT = time.time()
        return _FACE_INDEX


def _match_headshot(index: Dict[Tuple[str, str], List[Dict[str, str]]], team: str, name: str) -> str:
    parts = normalize_player_name(name).split()
    if not parts:
        return ""
    last = parts[-1]
    cands = index.get((str(team or "").upper(), last)) or []
    if len(parts) > 1:
        full = " ".join(parts)
        for cand in cands:
            if cand["full"] == full or cand["first"] == parts[0]:
                return cand["url"]
        return ""
    if len(cands) == 1:
        return cands[0]["url"]
    return ""


def _confirm_written(index: int, expected: str) -> None:
    lines = DYNASTY_RATINGS_PATH.read_text(encoding="utf-8").splitlines()
    if index >= len(lines) or lines[index].strip() != expected.strip():
        raise ValueError("dynasty_ratings.txt did not keep that change.")

SKATER_KEYS = ("overall", "character", "offence", "defence", "transition", "mental", "physical", "potential")
GOALIE_KEYS = ("overall", "glove", "blocker", "stick", "potential")

_GROUP_FOR_NHL = {
    "forward": "forward",
    "defense": "defense",
    "defence": "defense",
    "goalie": "goalie",
}


def _clamp(value: Any) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise ValueError("rating must be a whole number")
    return max(1, min(99, n))


def _newline(sample: str) -> str:
    return "\r\n" if "\r\n" in sample[:400] else "\n"


def _read() -> Tuple[str, List[str]]:
    text = DYNASTY_RATINGS_PATH.read_text(encoding="utf-8")
    return text, text.splitlines(keepends=True)


def _write(lines: List[str]) -> None:
    DYNASTY_RATINGS_PATH.write_text("".join(lines), encoding="utf-8")


def _chapters_from_match(sk_m, g_m) -> Tuple[bool, Dict[str, int]]:
    if sk_m:
        return False, {
            "overall": int(sk_m.group(2)),
            "character": int(sk_m.group(3)),
            "offence": int(sk_m.group(4)),
            "defence": int(sk_m.group(5)),
            "transition": int(sk_m.group(6)),
            "mental": int(sk_m.group(7)),
            "physical": int(sk_m.group(8)),
            "potential": int(sk_m.group(9)),
        }
    return True, {
        "overall": int(g_m.group(2)),
        "glove": int(g_m.group(3)),
        "blocker": int(g_m.group(4)),
        "stick": int(g_m.group(5)),
        "potential": int(g_m.group(6)),
    }


def _format_tail(is_goalie: bool, chapters: Dict[str, int]) -> str:
    if is_goalie:
        c = {k: _clamp(chapters.get(k, 70)) for k in GOALIE_KEYS}
        return f"{c['overall']} ovr, {c['glove']} glove, {c['blocker']} blocker, {c['stick']} stick, {c['potential']} pot"
    c = {k: _clamp(chapters.get(k, 70)) for k in SKATER_KEYS}
    return (
        f"{c['overall']} ovr, {c['character']} cha, {c['offence']} off, {c['defence']} def, "
        f"{c['transition']} tra, {c['mental']} men, {c['physical']} phy, {c['potential']} pot"
    )


def _replace_tail(raw_line: str, tail: str) -> str:
    body = raw_line.rstrip("\r\n")
    ending = raw_line[len(body):] or "\n"
    name, _sep, _rest = body.partition(":")
    return f"{name}: {tail}{ending}"


def _walk(lines: List[str]):
    team_name = ""
    abbr = ""
    level = ""
    group = ""
    section = ""
    from services.dynasty_ratings_parser import _team_abbr_from_header

    for index, raw in enumerate(lines):
        line = raw.strip()
        if not line:
            continue
        team_m = TEAM_HEADER_RE.match(line)
        if team_m:
            team_name = team_m.group(1).strip()
            abbr = _team_abbr_from_header(team_name)
            level = ""
            group = ""
            section = ""
            continue
        sec_m = SECTION_RE.match(line)
        if sec_m:
            section = sec_m.group(1).strip()
            level, group = _parse_level_from_section(section)
            continue
        if level not in ("nhl", "ahl", "prospect"):
            continue
        sk_m = SKATER_LINE_RE.match(line)
        g_m = GOALIE_LINE_RE.match(line)
        if not sk_m and not g_m:
            continue
        name_raw = (sk_m or g_m).group(1).strip()
        parsed = _parse_name_field(name_raw)
        if not parsed:
            continue
        primary, _keys, position = parsed
        is_goalie, chapters = _chapters_from_match(sk_m, g_m)
        yield {
            "id": str(index),
            "line": index,
            "name": primary,
            "raw_name": name_raw,
            "team": abbr,
            "team_name": team_name,
            "level": level,
            "group": "goalie" if is_goalie else group,
            "section": section,
            "position": position or ("G" if is_goalie else ""),
            "goalie": is_goalie,
            "chapters": chapters,
        }


def list_players() -> Dict[str, Any]:
    _text, lines = _read()
    rows = list(_walk(lines))
    teams = []
    seen = set()
    for row in rows:
        if row["team"] in seen:
            continue
        seen.add(row["team"])
        teams.append({"abbr": row["team"], "name": row["team_name"]})
    faces = _face_index()
    for row in rows:
        row["logo"] = _team_logo_url(row["team"])
        row["headshot"] = _match_headshot(faces, row["team"], row["name"])
    return {
        "path": str(DYNASTY_RATINGS_PATH),
        "count": len(rows),
        "teams": teams,
        "players": rows,
    }


def _find_line(lines: List[str], player_id: str, raw_name: str) -> int:
    try:
        index = int(player_id)
    except (TypeError, ValueError):
        index = -1
    if 0 <= index < len(lines) and raw_name and lines[index].strip().startswith(raw_name + ":"):
        return index
    needle = f"{raw_name}:"
    for i, raw in enumerate(lines):
        if raw.strip().startswith(needle):
            return i
    raise ValueError("That row is no longer where it was. Reload the page.")


def save_player(player_id: str, raw_name: str, chapters: Dict[str, Any], goalie: bool) -> Dict[str, Any]:
    with _LOCK:
        _text, lines = _read()
        index = _find_line(lines, player_id, raw_name)
        line = lines[index].strip()
        is_goalie = bool(GOALIE_LINE_RE.match(line))
        if is_goalie != bool(goalie) and GOALIE_LINE_RE.match(line):
            is_goalie = True
        tail = _format_tail(is_goalie, chapters)
        lines[index] = _replace_tail(lines[index], tail)
        written = lines[index].strip()
        _write(lines)
        _confirm_written(index, written)
    return {
        "ok": True,
        "id": str(index),
        "saved_line": written,
        "path": str(DYNASTY_RATINGS_PATH),
        "chapters": {k: _clamp(chapters[k]) for k in (GOALIE_KEYS if is_goalie else SKATER_KEYS)},
    }


def save_many(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Write every edited row in one pass, then read the file back."""
    if not items:
        return {"ok": True, "count": 0, "saved": [], "path": str(DYNASTY_RATINGS_PATH)}
    with _LOCK:
        _text, lines = _read()
        planned: List[Tuple[int, str]] = []
        for item in items:
            index = _find_line(lines, str(item.get("id") or ""), str(item.get("raw_name") or ""))
            line = lines[index].strip()
            is_goalie = bool(GOALIE_LINE_RE.match(line))
            chapters = item.get("chapters") or {}
            tail = _format_tail(is_goalie, chapters)
            lines[index] = _replace_tail(lines[index], tail)
            planned.append((index, lines[index].strip()))
        _write(lines)
        disk = DYNASTY_RATINGS_PATH.read_text(encoding="utf-8").splitlines()
        saved = []
        for index, expected in planned:
            if index >= len(disk) or disk[index].strip() != expected:
                raise ValueError("dynasty_ratings.txt did not keep every change.")
            saved.append(expected)
    return {"ok": True, "count": len(saved), "saved": saved, "path": str(DYNASTY_RATINGS_PATH)}


def _pocket(line: str) -> str:
    key = str(line or "").strip().rstrip(":").lower()
    if key in ("forwards", "forward"):
        return "forward"
    if key in ("defence", "defense", "defencemen", "defensemen"):
        return "defense"
    if key in ("goalies", "goalie"):
        return "goalie"
    return ""


def _section_matches(section_title: str, level: str, group: str) -> bool:
    lv, grp = _parse_level_from_section(section_title)
    if lv != level:
        return False
    if level in ("ahl", "prospect"):
        return True
    return grp == group


def add_player(
    *,
    name: str,
    team: str,
    level: str,
    group: str,
    position: str = "",
    chapters: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    name = " ".join(str(name or "").split())
    if not name or ":" in name:
        raise ValueError("Enter a player name without a colon.")
    level = str(level or "").lower()
    if level not in ("nhl", "ahl", "prospect"):
        raise ValueError("Level must be NHL, AHL, or rights held.")
    group = _GROUP_FOR_NHL.get(str(group or "").lower(), "")
    if level == "nhl" and not group:
        raise ValueError("Pick forwards, defence, or goalies.")
    if level != "nhl" and not group:
        group = "forward"
    team_key = str(team or "").strip().upper()
    is_goalie = group == "goalie"
    pos = str(position or "").strip().upper()
    label = name
    if pos:
        label = f"{name} ({pos})"
    chapters = dict(chapters or {})
    base = _clamp(chapters.get("overall", 75))
    for key in (GOALIE_KEYS if is_goalie else SKATER_KEYS):
        chapters.setdefault(key, base)
    tail = _format_tail(is_goalie, chapters)

    with _LOCK:
        text, lines = _read()
        from services.dynasty_ratings_parser import _team_abbr_from_header

        in_team = False
        in_section = False
        seen_pocket = False
        active_pocket = False
        last_in_section: Optional[int] = None
        last_any: Optional[int] = None
        team_found = False
        for index, raw in enumerate(lines):
            stripped = raw.strip()
            team_m = TEAM_HEADER_RE.match(stripped)
            if team_m:
                if in_section and (last_in_section is not None or last_any is not None):
                    break
                header = team_m.group(1).strip()
                in_team = _team_abbr_from_header(header) == team_key or header.upper() == team_key
                if in_team:
                    team_found = True
                in_section = False
                continue
            if not in_team:
                continue
            sec_m = SECTION_RE.match(stripped)
            if sec_m:
                if in_section and (last_in_section is not None or last_any is not None):
                    break
                in_section = _section_matches(sec_m.group(1), level, group if level == "nhl" else "mixed")
                seen_pocket = False
                active_pocket = False
                continue
            if not in_section:
                continue
            pocket = _pocket(stripped)
            if pocket:
                if seen_pocket and active_pocket and pocket != group and last_in_section is not None:
                    break
                seen_pocket = True
                active_pocket = pocket == group
                continue
            if SKATER_LINE_RE.match(stripped) or GOALIE_LINE_RE.match(stripped):
                if stripped.startswith(label + ":") or stripped.startswith(name + ":"):
                    raise ValueError(f"{label} is already in that section.")
                last_any = index
                if not seen_pocket or active_pocket:
                    last_in_section = index
        if last_in_section is None:
            last_in_section = last_any
        if not team_found:
            raise ValueError(f"No team block for {team_key}.")
        if last_in_section is None:
            raise ValueError("That team has no matching NHL, AHL, or rights section to add into.")
        nl = _newline(text)
        written = f"{label}: {tail}"
        lines.insert(last_in_section + 1, written + nl)
        new_index = last_in_section + 1
        _write(lines)
        _confirm_written(new_index, written)
    return {"ok": True, "id": str(new_index), "name": name, "saved_line": written, "path": str(DYNASTY_RATINGS_PATH)}


PAGE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Dynasty ratings</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; font: 14px/1.4 Segoe UI, sans-serif; background: #12171c; color: #e7eef4; }
  header { padding: 16px 20px 8px; }
  h1 { margin: 0 0 4px; font-size: 22px; }
  p.note { margin: 0; color: #9aafbf; }
  .bar { display: flex; flex-wrap: wrap; gap: 8px; padding: 12px 20px; position: sticky; top: 0; background: #12171c; z-index: 2; }
  input, select, button { font: inherit; }
  input, select { background: #1c262e; color: inherit; border: 1px solid #31414d; border-radius: 6px; padding: 6px 8px; }
  button { background: #243644; color: inherit; border: 1px solid #3d5566; border-radius: 6px; padding: 4px 8px; cursor: pointer; }
  button:hover { background: #2e4656; }
  .sheet { overflow: auto; max-height: calc(100vh - 210px); }
  table { width: max-content; min-width: 100%; border-collapse: separate; border-spacing: 0; }
  th, td { padding: 6px 8px; text-align: left; border-bottom: 1px solid #24313a; white-space: nowrap; background: #12171c; }
  th { color: #9aafbf; font-weight: 600; cursor: pointer; position: sticky; top: 0; z-index: 3; }
  td.who, th.who { position: sticky; left: 0; z-index: 2; min-width: 240px; }
  th.who { z-index: 4; }
  tr:hover td { background: #1a242c; }
  .person { display: flex; align-items: center; gap: 10px; }
  .mug { width: 36px; height: 36px; border-radius: 50%; object-fit: cover; background: #24313a; flex: 0 0 36px; }
  .mug.fallback { display: inline-flex; align-items: center; justify-content: center; font-size: 11px; font-weight: 700; color: #d5e2ea; }
  .who .name { font-weight: 650; }
  .who .sub { color: #8ea0ae; font-size: 12px; }
  .club { display: inline-flex; align-items: center; gap: 6px; }
  .logo { width: 22px; height: 22px; object-fit: contain; }
  .muted { color: #8ea0ae; }
  .cell { display: inline-flex; align-items: center; gap: 2px; }
  .step { width: 22px; height: 22px; padding: 0; display: inline-flex; align-items: center; justify-content: center; border-radius: 4px; }
  .step svg { display: block; }
  .skill { color: #8ea0ae; font-size: 10px; letter-spacing: 0.04em; min-width: 1.8em; }
  .num { min-width: 1.6em; text-align: center; font-variant-numeric: tabular-nums; font-weight: 700; }
  .elite { color: #f2c14e; } .high { color: #7dce8a; } .good { color: #6ec8c8; }
  .mid { color: #8eb4e8; } .low { color: #c5d0d8; } .depth { color: #8a7568; }
  .add { display: flex; flex-wrap: wrap; gap: 8px; align-items: end; padding: 0 20px 12px; }
  .add label { display: flex; flex-direction: column; gap: 2px; color: #9aafbf; font-size: 12px; }
  #status { min-height: 1.2em; padding: 0 20px 8px; color: #f2c14e; }
  #saveAll { background: #2f6a3a; font-weight: 650; }
  #saveAll:disabled { opacity: 0.4; cursor: default; }
  .cell.dirty { background: #3a3420; border-radius: 4px; padding: 1px 2px; }
  .lvl-nhl { color: #f2c14e; } .lvl-ahl { color: #7eb6e0; } .lvl-prospect { color: #d7a4e8; }
</style>
</head>
<body>
<header>
  <h1>Dynasty ratings</h1>
  <p class="note">NHL, AHL, and rights-held prospects. Arrows change the number on the row. Save writes every change into dynasty_ratings.txt.</p>
</header>
<div class="bar">
  <input id="q" placeholder="Search name" />
  <select id="team"><option value="">All teams</option></select>
  <select id="level"><option value="">NHL, AHL, and rights</option><option value="nhl">NHL</option><option value="ahl">AHL</option><option value="prospect">Rights held</option></select>
  <select id="kind"><option value="">Skaters and goalies</option><option value="skater">Skaters</option><option value="goalie">Goalies</option></select>
  <button type="button" id="saveAll" disabled>Save</button>
</div>
<div id="status"></div>
<form class="add" id="add">
  <label>Name <input name="name" required placeholder="New player" /></label>
  <label>Team <select name="team" id="addTeam" required></select></label>
  <label>Level <select name="level"><option value="nhl">NHL</option><option value="ahl">AHL</option><option value="prospect">Rights held</option></select></label>
  <label>Group <select name="group"><option value="forward">Forwards</option><option value="defense">Defence</option><option value="goalie">Goalies</option></select></label>
  <label>Pos <input name="position" placeholder="C" size="4" /></label>
  <label>Ovr <input name="overall" type="number" min="1" max="99" value="75" /></label>
  <button type="submit">Add player</button>
</form>
<div class="sheet">
<table>
  <thead>
    <tr>
      <th class="who" data-sort="name">Player</th>
      <th data-sort="team">Team</th>
      <th data-sort="level">Level</th>
      <th data-sort="position">Pos</th>
      <th data-sort="overall">Ovr</th>
      <th class="ch">Cha</th><th class="ch">Off</th><th class="ch">Def</th>
      <th class="ch">Tra</th><th class="ch">Men</th><th class="ch">Phy</th><th class="ch">Pot</th>
    </tr>
  </thead>
  <tbody id="rows"></tbody>
</table>
</div>
<script>
const SKATER = ["character","offence","defence","transition","mental","physical","potential"];
const GOALIE = ["glove","blocker","stick","potential"];
const LABELS = {character:"Cha",offence:"Off",defence:"Def",transition:"Tra",mental:"Men",physical:"Phy",potential:"Pot",glove:"Glv",blocker:"Blk",stick:"Stk"};
let players = [];
let baseline = {};
let sortKey = "name";
let sortDir = 1;

function escapeHtml(s) {
  return String(s).replace(/[&<>"]/g, ch => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[ch]));
}
function tone(n) {
  n = Number(n);
  if (n >= 90) return "elite";
  if (n >= 85) return "high";
  if (n >= 80) return "good";
  if (n >= 75) return "mid";
  if (n >= 70) return "low";
  return "depth";
}
function keysFor(p) { return p.goalie ? GOALIE : SKATER; }
function status(text) { document.getElementById("status").textContent = text || ""; }

function filtered() {
  const q = document.getElementById("q").value.trim().toLowerCase();
  const team = document.getElementById("team").value;
  const level = document.getElementById("level").value;
  const kind = document.getElementById("kind").value;
  let rows = players.filter(p => {
    if (team && p.team !== team) return false;
    if (level && p.level !== level) return false;
    if (kind === "goalie" && !p.goalie) return false;
    if (kind === "skater" && p.goalie) return false;
    if (q && !String(p.name).toLowerCase().includes(q) && !String(p.raw_name).toLowerCase().includes(q)) return false;
    return true;
  });
  rows.sort((a, b) => {
    let av = sortKey === "overall" ? a.chapters.overall : a[sortKey];
    let bv = sortKey === "overall" ? b.chapters.overall : b[sortKey];
    if (typeof av === "string") return av.localeCompare(bv) * sortDir;
    return (av - bv) * sortDir;
  });
  return rows;
}

const CHEV_UP = `<svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><path d="M2 6.5 L5 3.5 L8 6.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>`;
const CHEV_DN = `<svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><path d="M2 3.5 L5 6.5 L8 3.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>`;

function cell(p, key) {
  const n = p.chapters[key];
  if (n == null) return "<td></td>";
  const tag = key === "overall" ? "" : `<span class="skill">${LABELS[key] || ""}</span>`;
  const dirty = JSON.stringify(p.chapters) !== baseline[p.id] ? " dirty" : "";
  return `<td><span class="cell${dirty}">${tag}<button type="button" class="step" data-id="${p.id}" data-key="${key}" data-d="-1" aria-label="lower">${CHEV_DN}</button><span class="num ${tone(n)}" data-key="${key}">${n}</span><button type="button" class="step" data-id="${p.id}" data-key="${key}" data-d="1" aria-label="raise">${CHEV_UP}</button></span></td>`;
}
function chapterCells(p) {
  const keys = p.goalie ? ["glove", "blocker", "stick", null, null, null, "potential"] : SKATER;
  return keys.map(k => k ? cell(p, k) : "<td></td>").join("");
}

function levelLabel(level) {
  if (level === "prospect") return "Rights";
  return String(level || "").toUpperCase();
}
function detailText(data) {
  const detail = data && data.detail;
  if (Array.isArray(detail)) return detail.map(item => item.msg || "").filter(Boolean).join("; ");
  return detail || "";
}
function initials(name) {
  const parts = String(name || "?").trim().split(/\\s+/);
  const last = parts[parts.length - 1] || "?";
  return last.slice(0, 2).toUpperCase();
}
function mug(p) {
  const mark = escapeHtml(initials(p.name));
  if (!p.headshot) return `<span class="mug fallback">${mark}</span>`;
  const src = "/api/headshot-proxy?url=" + encodeURIComponent(p.headshot);
  return `<img class="mug" alt="" data-initials="${mark}" src="${src}">`;
}
function logo(p) {
  if (!p.logo) return "";
  return `<img class="logo" alt="" src="${escapeHtml(p.logo)}">`;
}

function render() {
  const body = document.getElementById("rows");
  const rows = filtered();
  body.innerHTML = rows.map(p => {
    return `<tr>
      <td class="who"><div class="person">${mug(p)}<div><div class="name">${escapeHtml(p.name)}</div><div class="sub">${levelLabel(p.level)} · ${escapeHtml(p.position || (p.goalie ? "G" : ""))}</div></div></div></td>
      <td><span class="club">${logo(p)}${escapeHtml(p.team)}</span></td>
      <td class="lvl-${p.level}">${levelLabel(p.level)}</td>
      <td class="muted">${escapeHtml(p.position || "")}</td>
      ${cell(p, "overall")}
      ${chapterCells(p)}
    </tr>`;
  }).join("");
  document.querySelector("h1").textContent = `Dynasty ratings (${rows.length})`;
  const goalie = document.getElementById("kind").value === "goalie";
  const labels = goalie ? ["Glv", "Blk", "Stk", "", "", "", "Pot"] : ["Cha", "Off", "Def", "Tra", "Men", "Phy", "Pot"];
  document.querySelectorAll("th.ch").forEach((th, i) => { th.textContent = labels[i] || ""; });
}

async function load() {
  const res = await fetch("/dynastyRatings/api/players");
  if (!res.ok) throw new Error("Could not read the ratings file");
  const data = await res.json();
  players = data.players || [];
  baseline = {};
  players.forEach(p => { baseline[p.id] = JSON.stringify(p.chapters); });
  const team = document.getElementById("team");
  const addTeam = document.getElementById("addTeam");
  const current = team.value;
  const opts = (data.teams || []).map(t => `<option value="${t.abbr}">${t.abbr} — ${t.name}</option>`).join("");
  team.innerHTML = `<option value="">All teams</option>` + opts;
  team.value = current;
  addTeam.innerHTML = opts;
  render();
  refreshSaveButton();
}

function changedPlayers() {
  return players.filter(p => JSON.stringify(p.chapters) !== baseline[p.id]);
}
function refreshSaveButton() {
  const btn = document.getElementById("saveAll");
  const n = changedPlayers().length;
  btn.disabled = n === 0;
  btn.textContent = n ? `Save ${n}` : "Save";
}
function labelFor(key) { return key === "overall" ? "Ovr" : (LABELS[key] || key); }

async function saveAll() {
  const changed = changedPlayers();
  if (!changed.length) { status("Nothing to save."); return true; }
  const btn = document.getElementById("saveAll");
  btn.disabled = true;
  btn.textContent = "Saving…";
  const res = await fetch("/dynastyRatings/api/save", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      players: changed.map(p => ({id: p.id, raw_name: p.raw_name, goalie: !!p.goalie, chapters: p.chapters}))
    })
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    status(detailText(data) || "Save failed. The file was not changed.");
    refreshSaveButton();
    return false;
  }
  changed.forEach(p => { baseline[p.id] = JSON.stringify(p.chapters); });
  document.querySelectorAll(".cell.dirty").forEach(el => el.classList.remove("dirty"));
  refreshSaveButton();
  status(`Saved ${data.count} in dynasty_ratings.txt.`);
  return true;
}

document.getElementById("rows").addEventListener("click", (ev) => {
  const btn = ev.target.closest("button.step");
  if (!btn) return;
  const p = players.find(row => row.id === btn.dataset.id);
  if (!p) return;
  const key = btn.dataset.key;
  const next = Math.max(1, Math.min(99, Number(p.chapters[key]) + Number(btn.dataset.d)));
  p.chapters[key] = next;
  const num = btn.parentElement.querySelector(".num");
  num.textContent = String(next);
  num.className = "num " + tone(next);
  const original = JSON.parse(baseline[p.id] || "{}");
  btn.parentElement.classList.toggle("dirty", Number(original[key]) !== next);
  refreshSaveButton();
  status(`${p.name} ${labelFor(key)} is ${next}. Press Save to write dynasty_ratings.txt.`);
});

document.getElementById("saveAll").addEventListener("click", () => { saveAll(); });
window.addEventListener("beforeunload", (ev) => {
  if (changedPlayers().length) { ev.preventDefault(); ev.returnValue = ""; }
});

document.getElementById("q").addEventListener("input", render);
document.getElementById("team").addEventListener("change", render);
document.getElementById("level").addEventListener("change", render);
document.getElementById("kind").addEventListener("change", render);
document.querySelectorAll("th[data-sort]").forEach(th => {
  th.addEventListener("click", () => {
    const key = th.dataset.sort;
    if (sortKey === key) sortDir *= -1;
    else { sortKey = key; sortDir = key === "name" || key === "team" ? 1 : -1; }
    render();
  });
});

document.getElementById("add").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  if (!(await saveAll())) return;
  const fd = new FormData(ev.target);
  const chapters = {overall: Number(fd.get("overall") || 75)};
  const res = await fetch("/dynastyRatings/api/players", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      name: fd.get("name"),
      team: fd.get("team"),
      level: fd.get("level"),
      group: fd.get("group"),
      position: fd.get("position"),
      chapters
    })
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) { status(detailText(data) || "Could not add that player"); return; }
  ev.target.name.value = "";
  status(`Added to dynasty_ratings.txt — ${data.saved_line || fd.get("name")}`);
  await load();
});

document.getElementById("rows").addEventListener("error", (ev) => {
  const img = ev.target;
  if (!img || img.tagName !== "IMG") return;
  if (img.classList.contains("logo")) { img.remove(); return; }
  if (!img.classList.contains("mug")) return;
  const fb = document.createElement("span");
  fb.className = "mug fallback";
  fb.textContent = img.dataset.initials || "";
  img.replaceWith(fb);
}, true);

load().catch(err => status(err.message));
</script>
</body>
</html>
"""


def _router():
    from fastapi import APIRouter, HTTPException
    from fastapi.responses import HTMLResponse

    router = APIRouter(tags=["dynasty-ratings"])

    @router.get("/dynastyRatings", response_class=HTMLResponse)
    def dynasty_ratings_page() -> HTMLResponse:
        return HTMLResponse(PAGE_HTML)

    @router.get("/dynastyRatings/api/players")
    def dynasty_ratings_players() -> Dict[str, Any]:
        return list_players()

    @router.post("/dynastyRatings/api/save")
    def dynasty_ratings_save_many(body: SaveManyBody) -> Dict[str, Any]:
        try:
            return save_many([item.model_dump() for item in body.players])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/dynastyRatings/api/players/{player_id}")
    def dynasty_ratings_save(player_id: str, body: SaveBody) -> Dict[str, Any]:
        try:
            return save_player(player_id, body.raw_name, body.chapters, body.goalie)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/dynastyRatings/api/players")
    def dynasty_ratings_add(body: AddBody) -> Dict[str, Any]:
        try:
            return add_player(
                name=body.name,
                team=body.team,
                level=body.level,
                group=body.group,
                position=body.position,
                chapters=body.chapters,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return router


router = _router()
