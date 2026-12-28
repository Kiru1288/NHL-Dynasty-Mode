"""
World Juniors (IIHF U20) — the real tournament format and everything around it.

Replaces the old single 11-team round robin, which needed 16 game days on an
11-day calendar (Dec 26 – Jan 5): the playoffs never surfaced, medals were never
awarded, and draft stock / development / storylines never ran.

What this module adds (bundle ``wjc_format_version`` 6):
  * Ten-nation field from a persistent U20 world ranking; the 11th nation sits in
    Division I-A. Two groups of five, seeded serpentine by last year's ranking.
  * A host nation and city that rotate each year (home crowd lift, attendance).
  * Preliminary round Dec 26–31, 3-2-1-0 points, 10-minute 3-on-3 overtime and a
    shootout; Jan 1 rest day; quarterfinals (A1–B4, A2–B3, B1–A4, B2–A3) and the
    relegation game Jan 2; re-seeded semifinals Jan 4; bronze and gold Jan 5
    (20-minute overtime in the final).
  * Promotion / relegation that carries into next year's field.
  * Realistic shot totals, goalie rotation in the prelims, tournament injuries,
    player of the game for each side, captains.
  * Directorate awards, MVP, media all-star team, top three players per nation.
  * A history book (seeded with real 2020–2025 medal winners) and an all-time
    medal table, plus camp cuts.
"""

from __future__ import annotations

import logging
import math
import random
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

FORMAT_VERSION = 6
FIELD_SIZE = 10

DEFAULT_RANKING = ["CAN", "USA", "SWE", "FIN", "CZE", "SVK", "SUI", "RUS", "GER", "LAT", "DEN"]

# Calendar door (1 = Dec 26 … 11 = Jan 5).
GROUP_DAYS = {"A": [1, 2, 4, 5, 6], "B": [1, 3, 4, 5, 6]}
QF_DAY = 8
REL_DAY = 8
SF_DAY = 10
MEDAL_DAY = 11
PRELIM_LAST_DAY = 6

DAY_LABELS = {
    1: "Opening day", 2: "Preliminary round", 3: "Preliminary round", 4: "Preliminary round",
    5: "Preliminary round", 6: "New Year's Eve", 7: "Rest day", 8: "Quarterfinals · Relegation",
    9: "Rest day", 10: "Semifinals", 11: "Medal day",
}

HOST_ROTATION = ["USA", "CAN", "SWE", "CAN", "CZE", "FIN", "CAN", "USA", "SUI", "SVK", "CAN", "SWE"]  # from 2026
HOST_CITIES = {
    "CAN": [("Edmonton & Red Deer", 18500), ("Ottawa", 18600), ("Halifax & Moncton", 10500),
            ("Saskatoon & Regina", 15000), ("Vancouver & Victoria", 18900), ("Calgary", 19300)],
    "USA": [("Minneapolis–St. Paul", 17900), ("Buffalo", 19000), ("Boston", 17500)],
    "SWE": [("Gothenburg", 12000), ("Stockholm", 13800)],
    "CZE": [("Pardubice & Brno", 10200), ("Ostrava", 9800)],
    "FIN": [("Helsinki & Tampere", 13400)],
    "SUI": [("Zurich & Basel", 11200)],
    "SVK": [("Bratislava", 10000)],
}

# Real medal results before the franchise began (gold, silver, bronze).
REAL_HISTORY = [
    {"year": 2020, "host": "CZE", "city": "Ostrava & Třinec", "gold": "CAN", "silver": "RUS", "bronze": "SWE"},
    {"year": 2021, "host": "CAN", "city": "Edmonton", "gold": "USA", "silver": "CAN", "bronze": "FIN"},
    {"year": 2022, "host": "CAN", "city": "Edmonton", "gold": "CAN", "silver": "FIN", "bronze": "SWE"},
    {"year": 2023, "host": "CAN", "city": "Halifax & Moncton", "gold": "CAN", "silver": "CZE", "bronze": "USA"},
    {"year": 2024, "host": "SWE", "city": "Gothenburg", "gold": "USA", "silver": "SWE", "bronze": "CZE"},
    {"year": 2025, "host": "CAN", "city": "Ottawa", "gold": "USA", "silver": "FIN", "bronze": "CZE"},
]


def _fs():
    import services.franchise_sim as fs

    return fs


# ============================================================ field & groups
def world_ranking(session: Any) -> List[str]:
    meta = [c for c, _ in _fs()._wjc_countries_meta()]
    rk = list(getattr(session, "wjc_world_ranking", None) or [])
    rk = [c for c in rk if c in meta]
    for c in DEFAULT_RANKING + meta:
        if c in meta and c not in rk:
            rk.append(c)
    return rk


def host_for(sy: int) -> Dict[str, Any]:
    """WJC played Dec ``sy`` – Jan ``sy+1`` is the ``sy+1`` tournament."""
    year = int(sy) + 1
    k = max(0, year - 2026)
    L = len(HOST_ROTATION)
    code = HOST_ROTATION[k % L]
    cities = HOST_CITIES.get(code) or [("Host city", 12000)]
    idx = sum(1 for i in range(k) if HOST_ROTATION[i % L] == code) % len(cities)
    city, cap = cities[idx]
    return {"code": code, "city": city, "capacity": cap, "year": year}


def field_and_groups(session: Any) -> Tuple[List[str], Dict[str, List[str]], List[str]]:
    rk = world_ranking(session)
    field = rk[:FIELD_SIZE]
    division = rk[FIELD_SIZE:]
    a_idx = [0, 3, 4, 7, 8]
    b_idx = [1, 2, 5, 6, 9]
    groups = {"A": [field[i] for i in a_idx if i < len(field)], "B": [field[i] for i in b_idx if i < len(field)]}
    return field, groups, division


def _group_rounds(teams: List[str]) -> List[List[Tuple[str, str]]]:
    """Circle method for five teams: five rounds of two games, one bye each."""
    t = list(teams) + ([None] if len(teams) % 2 else [])
    n = len(t)
    rounds = []
    for r in range(n - 1):
        pairs = []
        for i in range(n // 2):
            a, b = t[i], t[n - 1 - i]
            if a is not None and b is not None:
                pairs.append((a, b) if (r + i) % 2 == 0 else (b, a))
        rounds.append(pairs)
        t = [t[0]] + [t[-1]] + t[1:-1]
    return rounds


# ============================================================ game simulation
def _strength(pbc: Dict[str, List[Dict[str, Any]]], code: str, host: str) -> float:
    s = _fs()._wjc_team_strength(pbc, code)
    if code == host:
        s += 0.012
    return s


def sim_score(rng: random.Random, home: str, away: str, pbc: Dict[str, List[Dict[str, Any]]], *,
              stage: str, host: str) -> Dict[str, Any]:
    hr = _strength(pbc, home, host)
    ar = _strength(pbc, away, host)
    diff = hr - ar
    base = 2.75 if stage != "prelim" else 3.1
    lam_h = max(0.35, base + diff * 7.0)
    lam_a = max(0.35, base - diff * 7.0)
    hg = _poisson(rng, lam_h)
    ag = _poisson(rng, lam_a)
    decided = "REG"
    if hg == ag:
        ot_len = 20 if stage == "gold" else 10
        p_ot = 0.72 if ot_len == 20 else 0.56
        p_home = 1.0 / (1.0 + math.exp(-diff * 22))
        if rng.random() < p_ot:
            decided = "OT"
        else:
            decided = "SO"
            p_home = 0.5 + (p_home - 0.5) * 0.35
        if rng.random() < p_home:
            hg += 1
        else:
            ag += 1
    return {"home_goals": int(hg), "away_goals": int(ag), "decided": decided,
            "overtime": decided in ("OT", "SO"), "shootout": decided == "SO", "strength_diff": round(diff, 4)}


def _poisson(rng: random.Random, lam: float) -> int:
    L = math.exp(-lam)
    k, p = 0, 1.0
    while True:
        p *= rng.random()
        if p <= L:
            return min(k, 11)
        k += 1


# ============================================================ standings
def standings(codes: List[str], label_by: Dict[str, str], games: List[Dict[str, Any]],
              groups: Optional[Dict[str, List[str]]] = None) -> List[Dict[str, Any]]:
    """IIHF 3-2-1-0 table per group (combined list, group A first)."""
    group_of = {}
    for g, teams in (groups or {"": codes}).items():
        for c in teams:
            group_of[c] = g
    st = {c: {"gp": 0, "w": 0, "otw": 0, "otl": 0, "l": 0, "gf": 0, "ga": 0, "pts": 0} for c in group_of}
    h2h: Dict[Tuple[str, str], int] = {}
    for g in games:
        if g.get("is_playoff"):
            continue
        h, a = str(g["home"]), str(g["away"])
        if h not in st or a not in st:
            continue
        hg, ag = int(g["home_goals"]), int(g["away_goals"])
        extra = bool(g.get("overtime"))
        for c, gf, ga in ((h, hg, ag), (a, ag, hg)):
            st[c]["gp"] += 1
            st[c]["gf"] += gf
            st[c]["ga"] += ga
        win, lose = (h, a) if hg > ag else (a, h)
        if extra:
            st[win]["otw"] += 1
            st[win]["pts"] += 2
            st[lose]["otl"] += 1
            st[lose]["pts"] += 1
            h2h[(win, lose)] = h2h.get((win, lose), 0) + 2
            h2h[(lose, win)] = h2h.get((lose, win), 0) + 1
        else:
            st[win]["w"] += 1
            st[win]["pts"] += 3
            st[lose]["l"] += 1
            h2h[(win, lose)] = h2h.get((win, lose), 0) + 3
    rows: List[Dict[str, Any]] = []
    for gname in sorted({v for v in group_of.values()}):
        teams = [c for c, gg in group_of.items() if gg == gname]

        def key(c: str) -> Tuple:
            s = st[c]
            tied = [o for o in teams if o != c and st[o]["pts"] == s["pts"]]
            h2 = sum(h2h.get((c, o), 0) for o in tied)
            return (-s["pts"], -h2, -(s["gf"] - s["ga"]), -s["gf"], c)

        for place, c in enumerate(sorted(teams, key=key), start=1):
            s = st[c]
            rows.append({
                "place": place, "group": gname, "code": c, "label": label_by.get(c, c),
                "gp": s["gp"], "w": s["w"], "otw": s["otw"], "otl": s["otl"], "l": s["l"],
                "gf": s["gf"], "ga": s["ga"], "diff": s["gf"] - s["ga"], "pts": s["pts"],
                "status": "qf" if place <= 4 else "relegation",
            })
    return rows


# ============================================================ box-score fixes
def _fix_shots(rng: random.Random, game: Dict[str, Any]) -> None:
    box = game.get("box_score") or {}
    diff = float(game.get("strength_diff") or 0)
    for side, opp, sgn in (("home", "away", 1), ("away", "home", -1)):
        goals = int(game.get(f"{side}_goals") or 0)
        target = int(round(rng.gauss(29 + sgn * diff * 70 + goals * 1.2, 4.5)))
        target = max(goals + 12, min(48, target))
        lines = [r for r in (box.get(side) or []) if isinstance(r, dict)]
        raw = sum(max(1, int(r.get("sog") or 0)) for r in lines) or 1
        for r in lines:
            r["sog"] = max(int(r.get("g") or 0), int(round(max(1, int(r.get("sog") or 0)) * target / raw)))
        game[f"{side}_shots"] = max(target, sum(int(r.get("sog") or 0) for r in lines))
    for side, opp in (("home", "away"), ("away", "home")):
        gl = box.get(f"{side}_goalie")
        if isinstance(gl, dict):
            sa = int(game.get(f"{opp}_shots") or 0)
            ga = int(game.get(f"{opp}_goals") or 0)
            if game.get("shootout"):
                ga = max(0, ga - (1 if int(game.get(f"{opp}_goals") or 0) > int(game.get(f"{side}_goals") or 0) else 0))
            gl["sa"] = sa
            gl["ga"] = ga
            gl["sv"] = max(0, sa - ga)
            gl["sv_pct"] = round(gl["sv"] / sa, 3) if sa else 1.0
            gl["shutout"] = bool(ga == 0 and int(game.get(f"{side}_goals") or 0) > 0)
            won = int(game.get(f"{side}_goals") or 0) > int(game.get(f"{opp}_goals") or 0)
            gl["w"], gl["l"] = (1, 0) if won else (0, 1)
            if game.get("overtime") and not won:
                gl["otl"] = 1


def _player_of_game(game: Dict[str, Any], side: str) -> Optional[Dict[str, Any]]:
    box = game.get("box_score") or {}
    gl = box.get(f"{side}_goalie")
    if isinstance(gl, dict) and (gl.get("shutout") or float(gl.get("sv_pct") or 0) >= 0.95 and int(gl.get("sa") or 0) >= 30):
        return {"player_id": gl.get("player_id"), "name": gl.get("name"), "position": "G",
                "line": f"{gl.get('sv')}/{gl.get('sa')} saves"}
    lines = [r for r in (box.get(side) or []) if isinstance(r, dict)]
    if lines:
        best = max(lines, key=lambda r: (int(r.get("pts") or 0), int(r.get("g") or 0), int(r.get("sog") or 0)))
        if int(best.get("pts") or 0) > 0:
            return {"player_id": best.get("player_id"), "name": best.get("name"), "position": best.get("position"),
                    "line": f"{best.get('g')}G {best.get('a')}A"}
    if isinstance(gl, dict):
        return {"player_id": gl.get("player_id"), "name": gl.get("name"), "position": "G",
                "line": f"{gl.get('sv')}/{gl.get('sa')} saves"}
    return None


def _pbc_for_game(pbc: Dict[str, List[Dict[str, Any]]], game: Dict[str, Any], injured: set,
                  rng: random.Random, host: str) -> Dict[str, List[Dict[str, Any]]]:
    """Prospect pools for one game: injured players sit, backups start some prelim games."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for side in ("home", "away"):
        code = str(game.get(side) or "")
        rows = [r for r in pbc.get(code, []) if str(r.get("player_id") or "") not in injured]
        goalies = sorted([r for r in rows if str(r.get("position") or "").upper() == "G"], key=lambda r: -float(r.get("ovr") or 0))
        if not game.get("is_playoff") and len(goalies) >= 2:
            opp = str(game.get("away" if side == "home" else "home") or "")
            mine, theirs = _strength(pbc, code, host), _strength(pbc, opp, host)
            if mine - theirs > 0.035 and rng.random() < 0.6:
                rows = [r for r in rows if r is not goalies[0]]
        out[code] = rows
    return out


# ============================================================ the bundle
def simulate_bundle(session: Any, rng: random.Random) -> Dict[str, Any]:
    fs = _fs()
    sy = int(getattr(session, "season_calendar_year", 2025) or 2025)
    countries = fs._wjc_countries_meta()
    label_by = {c: lab for c, lab in countries}
    field, groups, division = field_and_groups(session)
    host = host_for(sy)
    all_prospects, pbc = fs._collect_wjc_tournament_prospects(session, rng, field, label_by)
    captains = _pick_captains(pbc)
    for code, pid in captains.items():
        for r in pbc.get(code, []):
            if str(r.get("player_id")) == pid:
                r["captain"] = True

    # -------- preliminary round
    prelim: List[Dict[str, Any]] = []
    for gname, teams in groups.items():
        for rnd, pairs in zip(GROUP_DAYS[gname], _group_rounds(teams)):
            for h, a in pairs:
                prelim.append(_new_game(h, a, label_by, round_label="Preliminary Round", group=gname, day=rnd))
    games_in_order: List[Dict[str, Any]] = []
    for g in sorted(prelim, key=lambda x: (x["game_day"], x["group"])):
        g.update(sim_score(rng, g["home"], g["away"], pbc, stage="prelim", host=host["code"]))
        games_in_order.append(g)
    table = standings(field, label_by, games_in_order, groups)
    pos = {(r["group"], r["place"]): r["code"] for r in table}

    def play(h: str, a: str, label: str, day: int, stage: str) -> Dict[str, Any]:
        g = _new_game(h, a, label_by, round_label=label, group="", day=day, playoff=True)
        g.update(sim_score(rng, h, a, pbc, stage=stage, host=host["code"]))
        w, l = (h, a) if g["home_goals"] > g["away_goals"] else (a, h)
        g.update({"winner": w, "loser": l, "winner_label": label_by.get(w, w), "loser_label": label_by.get(l, l)})
        return g

    qf_pairs = [(pos[("A", 1)], pos[("B", 4)]), (pos[("A", 2)], pos[("B", 3)]),
                (pos[("B", 1)], pos[("A", 4)]), (pos[("B", 2)], pos[("A", 3)])]
    qf = [play(h, a, "Quarterfinal", QF_DAY, "qf") for h, a in qf_pairs]
    rel = play(pos[("A", 5)], pos[("B", 5)], "Relegation", REL_DAY, "rel") if ("A", 5) in pos and ("B", 5) in pos else None
    seed_rank = {r["code"]: (r["place"], -r["pts"], -r["diff"], -r["gf"]) for r in table}
    qf_winners = sorted([g["winner"] for g in qf], key=lambda c: seed_rank.get(c, (9,)))
    sf = [play(qf_winners[0], qf_winners[3], "Semifinal", SF_DAY, "sf"),
          play(qf_winners[1], qf_winners[2], "Semifinal", SF_DAY, "sf")]
    bronze = play(sf[0]["loser"], sf[1]["loser"], "Bronze", MEDAL_DAY, "bronze")
    gold = play(sf[0]["winner"], sf[1]["winner"], "Gold Medal", MEDAL_DAY, "gold")
    games_in_order.extend(qf + ([rel] if rel else []) + sf + [bronze, gold])

    # -------- venues, box scores, injuries, players of the game
    game_rng = random.Random(rng.randint(0, 2**31 - 1))
    injured: set = set()
    injuries: List[Dict[str, Any]] = []
    built: List[Dict[str, Any]] = []
    cities = host["city"].split(" & ")
    slots = {}
    for g in games_in_order:
        day = g["game_day"]
        slot = slots.get(day, 0)
        slots[day] = slot + 1
        g["venue"] = cities[slot % len(cities)]
        g["start_time"] = ("10:00", "12:30", "15:00", "17:30", "20:00")[slot]
        fill = 0.62 + game_rng.random() * 0.28
        if host["code"] in (g["home"], g["away"]) or g.get("is_playoff"):
            fill = 0.9 + game_rng.random() * 0.1
        g["attendance"] = int(host["capacity"] * min(1.0, fill))
        pool = _pbc_for_game(pbc, g, injured, game_rng, host["code"])
        b = fs._build_wjc_game_box_score(game_rng, g, pool)
        _fix_shots(game_rng, b)
        _record_game_details(b, pbc, injured)
        b["pog_home"] = _player_of_game(b, "home")
        b["pog_away"] = _player_of_game(b, "away")
        if game_rng.random() < 0.08:
            side = game_rng.choice(("home", "away"))
            cands = [r for r in pool.get(str(b[side]), []) if str(r.get("position") or "").upper() != "G"]
            if cands:
                victim = game_rng.choice(cands)
                vid = str(victim.get("player_id") or "")
                injured.add(vid)
                inj = {"player_id": vid, "name": victim.get("name"), "country": b[side], "game_day": b["game_day"],
                       "round": b["round"], "injury": game_rng.choice(["upper-body", "lower-body", "shoulder", "knee", "concussion protocol", "ankle"]),
                       "is_user_prospect": bool(victim.get("is_user_prospect")), "out_for_tournament": True}
                injuries.append(inj)
                b["injury"] = inj
        built.append(b)
    rr_games = [g for g in built if not g.get("is_playoff")]
    by_round = {"Quarterfinal": [], "Semifinal": [], "Relegation": [], "Bronze": [], "Gold Medal": []}
    for g in built:
        if g.get("is_playoff"):
            by_round.setdefault(g["round"], []).append(g)
    playoffs = {
        "quarterfinals": by_round["Quarterfinal"], "semifinals": by_round["Semifinal"],
        "relegation": (by_round["Relegation"] or [None])[0],
        "bronze": by_round["Bronze"][0], "gold": by_round["Gold Medal"][0],
    }
    medals = {"gold": gold["winner"], "silver": gold["loser"], "bronze": bronze["winner"], "fourth": bronze["loser"]}
    medal_labels = {k: label_by.get(v, v) for k, v in medals.items()}

    # -------- final ranking, promotion/relegation, awards
    qf_losers = sorted([g["loser"] for g in qf], key=lambda c: seed_rank.get(c, (9,)))
    final_ranking = [medals["gold"], medals["silver"], medals["bronze"], medals["fourth"]] + qf_losers
    relegated = None
    if rel:
        final_ranking += [rel["winner"], rel["loser"]]
        relegated = rel["loser"]
    promoted = division[0] if division else None
    stats = fs._aggregate_wjc_player_stats(built)
    awards = compute_awards(stats, all_prospects, medals, label_by, captains)

    return {
        "countries": [{"code": c, "label": label_by[c]} for c in field],
        "all_countries": [{"code": c, "label": lab} for c, lab in countries],
        "division_ia": [{"code": c, "label": label_by.get(c, c)} for c in division],
        "groups": groups,
        "host": host,
        "rr_games": rr_games,
        "playoffs": playoffs,
        "medals": medals,
        "medal_labels": medal_labels,
        "tournament_prospects": all_prospects,
        "prospects_by_country": pbc,
        "captains": captains,
        "injuries": injuries,
        "awards": awards,
        "final_ranking": final_ranking,
        "relegated": relegated,
        "promoted": promoted,
        "camp_cuts": dict(getattr(session, "_wjc_camp_cuts", None) or {}),
        "rr_days_total": PRELIM_LAST_DAY,
        "day_labels": DAY_LABELS,
        "wjc_format_version": FORMAT_VERSION,
    }


def _new_game(h: str, a: str, label_by: Dict[str, str], *, round_label: str, group: str, day: int, playoff: bool = False) -> Dict[str, Any]:
    return {"home": h, "away": a, "home_label": label_by.get(h, h), "away_label": label_by.get(a, a),
            "round": round_label, "group": group, "game_day": int(day), "is_playoff": bool(playoff)}


def _pick_captains(pbc: Dict[str, List[Dict[str, Any]]]) -> Dict[str, str]:
    out = {}
    for code, rows in pbc.items():
        real = [r for r in rows if not str(r.get("player_id") or "").startswith("wjc_npc_") and str(r.get("position") or "").upper() != "G"]
        pool = real or [r for r in rows if str(r.get("position") or "").upper() != "G"]
        if not pool:
            continue
        best = max(pool, key=lambda r: (int(r.get("age") or 18) >= 19, float(r.get("ovr") or 0)))
        out[code] = str(best.get("player_id") or "")
    return out


def compute_awards(stats: List[Dict[str, Any]], prospects: List[Dict[str, Any]], medals: Dict[str, Any],
                   label_by: Dict[str, str], captains: Dict[str, str]) -> Dict[str, Any]:
    real_ids = {str(p.get("player_id")) for p in prospects if not str(p.get("player_id") or "").startswith("wjc_npc_")}

    def pick(rows: List[Dict[str, Any]], key, n: int = 1) -> List[Dict[str, Any]]:
        ranked = sorted(rows, key=key)
        real = [r for r in ranked if str(r.get("player_id")) in real_ids]
        return (real or ranked)[:n]

    def card(r: Dict[str, Any], why: str) -> Dict[str, Any]:
        return {"player_id": r.get("player_id"), "name": r.get("name"), "country": r.get("wjc_country"),
                "country_label": label_by.get(str(r.get("wjc_country")), r.get("wjc_country")), "position": r.get("position"),
                "line": why, "is_user_prospect": bool(r.get("is_user_prospect"))}

    medal_bonus = {medals.get("gold"): 3, medals.get("silver"): 2, medals.get("bronze"): 1}
    skaters = [r for r in stats if str(r.get("position") or "").upper() != "G"]
    dmen = [r for r in skaters if str(r.get("position") or "").upper() in ("D", "LD", "RD")]
    fwds = [r for r in skaters if r not in dmen]
    goalies = [r for r in stats if str(r.get("position") or "").upper() == "G" and int(r.get("gp") or 0) >= 3]

    def sline(r):
        return f"{r.get('g')}G {r.get('a')}A, {r.get('pts')} PTS in {r.get('gp')} GP"

    def gline(r):
        gaa = round(int(r.get("ga") or 0) / max(1, int(r.get("gp") or 1)), 2)
        return f"{float(r.get('sv_pct') or 0):.3f} SV%, {gaa} GAA, {r.get('shutouts', 0)} SO"

    out: Dict[str, Any] = {}
    g = pick(goalies, lambda r: (-float(r.get("sv_pct") or 0) - int(r.get("w") or 0) * 0.004, int(r.get("ga") or 0)))
    d = pick(dmen, lambda r: (-int(r.get("pts") or 0), -int(r.get("plus_minus") or 0)))
    f = pick(fwds, lambda r: (-int(r.get("pts") or 0), -int(r.get("g") or 0)))
    mvp = pick(skaters + goalies, lambda r: (-(int(r.get("pts") or 0) + medal_bonus.get(r.get("wjc_country"), 0)
                                               + (float(r.get("sv_pct") or 0) - 0.9) * 120 * (1 if str(r.get("position")) == "G" else 0)),
                                              -int(r.get("g") or 0)))
    top = pick(skaters, lambda r: (-int(r.get("pts") or 0), -int(r.get("g") or 0)))
    goals = pick(skaters, lambda r: (-int(r.get("g") or 0), -int(r.get("pts") or 0)))
    if g:
        out["best_goalie"] = card(g[0], gline(g[0]))
    if d:
        out["best_defenceman"] = card(d[0], sline(d[0]))
    if f:
        out["best_forward"] = card(f[0], sline(f[0]))
    if mvp:
        out["mvp"] = card(mvp[0], gline(mvp[0]) if str(mvp[0].get("position")) == "G" else sline(mvp[0]))
    if top:
        out["top_scorer"] = card(top[0], sline(top[0]))
    if goals:
        out["goal_leader"] = card(goals[0], f"{goals[0].get('g')} goals")
    all_star = []
    for r in pick(goalies, lambda r: (-float(r.get("sv_pct") or 0),), 1):
        all_star.append(card(r, gline(r)))
    for r in pick(dmen, lambda r: (-int(r.get("pts") or 0) - int(r.get("plus_minus") or 0) * 0.3,), 2):
        all_star.append(card(r, sline(r)))
    for r in pick(fwds, lambda r: (-int(r.get("pts") or 0), -int(r.get("g") or 0)), 3):
        all_star.append(card(r, sline(r)))
    out["all_star_team"] = all_star
    per_team: Dict[str, List[Dict[str, Any]]] = {}
    for code in label_by:
        rows = [r for r in stats if r.get("wjc_country") == code]
        if not rows:
            continue
        best = pick(rows, lambda r: (-(int(r.get("pts") or 0) * 1.0 + (float(r.get("sv_pct") or 0) - 0.88) * 60 *
                                       (1 if str(r.get("position")) == "G" else 0)),), 3)
        per_team[code] = [card(r, gline(r) if str(r.get("position")) == "G" else sline(r)) for r in best]
    out["best_three"] = per_team
    return out


# ============================================================ live payload
def stage_payload(session: Any, bundle: Dict[str, Any], current_day: int) -> Dict[str, Any]:
    """What is visible on calendar door ``current_day``: standings, bracket, completion."""
    countries = list(bundle.get("countries") or [])
    codes = [str(c["code"]) for c in countries]
    label_by = {str(c["code"]): str(c["label"]) for c in countries}
    rr_all = list(bundle.get("rr_games") or [])
    rr_slice = [g for g in rr_all if int(g.get("game_day") or 0) <= current_day]
    table = standings(codes, label_by, rr_slice, bundle.get("groups"))
    po_all = bundle.get("playoffs") or {}
    po_out: Dict[str, Any] = {}
    for key in ("quarterfinals", "semifinals"):
        vis = [g for g in (po_all.get(key) or []) if int(g.get("game_day") or 99) <= current_day]
        if vis:
            po_out[key] = vis
    for key in ("relegation", "bronze", "gold"):
        g = po_all.get(key)
        if isinstance(g, dict) and int(g.get("game_day") or 99) <= current_day:
            po_out[key] = g
    # Matchups that are set but not yet played (so the bracket shows who's coming).
    upcoming = []
    if current_day >= PRELIM_LAST_DAY:
        for key in ("quarterfinals", "semifinals"):
            for g in po_all.get(key) or []:
                if int(g.get("game_day") or 0) > current_day and _known_by(g, current_day):
                    upcoming.append(_unplayed(g))
        for key in ("relegation", "bronze", "gold"):
            g = po_all.get(key)
            if isinstance(g, dict) and int(g.get("game_day") or 0) > current_day and _known_by(g, current_day):
                upcoming.append(_unplayed(g))
    gold = po_all.get("gold") or {}
    complete = bool(gold) and int(gold.get("game_day") or 99) <= current_day
    return {"standings": table, "round_robin_games": rr_slice, "playoffs": po_out, "complete": complete,
            "upcoming_playoffs": upcoming}


def _known_by(g: Dict[str, Any], current_day: int) -> bool:
    """Pairings are known once the previous round is done."""
    day = int(g.get("game_day") or 0)
    rnd = str(g.get("round") or "")
    if rnd in ("Quarterfinal", "Relegation"):
        return current_day >= PRELIM_LAST_DAY
    if rnd == "Semifinal":
        return current_day >= QF_DAY
    return current_day >= SF_DAY and day == MEDAL_DAY


def _record_game_details(game, rosters, injured):
    """Allocate goals by period independently of the tournament random stream."""
    rng = random.Random(f"{game['game_day']}:{game['home']}:{game['away']}")
    extra = game.get("overtime") or game.get("shootout") or game.get("decided") in ("OT", "SO")
    periods = []
    for side in ("home", "away"):
        count = game[f"{side}_goals"]
        winner = int(bool(extra) and count == max(game["home_goals"], game["away_goals"]))
        scores = [0, 0, 0]
        for _ in range(count - winner):
            scores[rng.randrange(3)] += 1
        periods.append(scores + ([winner] if extra else []))
        box = game["box_score"]
        starter = (box.get(f"{side}_goalie") or {}).get("player_id")
        reserves = [p for p in rosters.get(game[side], []) if p.get("position") == "G"
                    and p.get("player_id") != starter and p.get("player_id") not in injured
                    and not (game.get("is_playoff") and p.get("wjc_loan_mode") == "partial")]
        backup = max(reserves, key=lambda p: float(p.get("ovr") or 0), default={})
        box[f"{side}_backup"] = backup.get("player_id")
    game["period_scores"] = list(zip(*periods))


def _unplayed(g: Dict[str, Any]) -> Dict[str, Any]:
    keep = ("home", "away", "home_label", "away_label", "round", "game_day", "is_playoff", "venue", "group", "start_time")
    return {k: g.get(k) for k in keep}


def extend_payload(session: Any, payload: Dict[str, Any], bundle: Dict[str, Any], current_day: int,
                   complete: bool, player_stats: List[Dict[str, Any]]) -> Dict[str, Any]:
    fs = _fs()
    payload["wjc_format"] = "groups" if bundle.get("groups") else "legacy"
    payload["groups"] = bundle.get("groups") or {}
    payload["host"] = bundle.get("host") or {}
    payload["upcoming_groups"] = [
        _unplayed(game) for game in bundle.get("rr_games") or []
        if int(game.get("game_day") or 0) > current_day
    ]
    payload["day_labels"] = bundle.get("day_labels") or DAY_LABELS
    payload["division_ia"] = bundle.get("division_ia") or []
    payload["all_countries"] = bundle.get("all_countries") or []
    payload["captains"] = bundle.get("captains") or {}
    payload["injuries"] = [i for i in (bundle.get("injuries") or []) if int(i.get("game_day") or 99) <= current_day]
    real = fs._wjc_client_visible_prospects(list(bundle.get("tournament_prospects") or []))
    stats_by = {str(r.get("player_id")): r for r in player_stats}
    rosters: Dict[str, Any] = {}
    for c in (bundle.get("countries") or []):
        code = str(c.get("code"))
        rows = []
        all_rows = (bundle.get("prospects_by_country") or {}).get(code) or []
        for r in all_rows:
            pid = str(r.get("player_id") or "")
            npc = pid.startswith("wjc_npc_")
            s = stats_by.get(pid) or {}
            rows.append({
                "player_id": pid, "name": r.get("name"), "position": r.get("position"), "age": r.get("age"),
                "ovr": round(float(r.get("ovr") or 0) * 100) if float(r.get("ovr") or 0) <= 1.5 else round(float(r.get("ovr") or 0)),
                "rights": r.get("owner_team_abbr") or r.get("owner_team_id"),
                "npc": npc, "captain": bool(r.get("captain")), "is_user_prospect": bool(r.get("is_user_prospect")),
                "club": r.get("junior_team") or r.get("nhl_team") or r.get("org_abbr") or "",
                "league": r.get("junior_league") or "", "draft": r.get("prospect_classification") or "",
                "gp": s.get("gp", 0), "g": s.get("g", 0), "a": s.get("a", 0), "pts": s.get("pts", 0),
                "plus_minus": s.get("plus_minus", 0), "sv_pct": s.get("sv_pct"), "w": s.get("w", 0),
                "injured": any(str(i.get("player_id")) == pid for i in payload["injuries"]),
            })
        rows.sort(key=lambda r: ({"G": 2, "D": 1, "LD": 1, "RD": 1}.get(str(r["position"]).upper(), 0), -int(r["ovr"] or 0)))
        rosters[code] = {"label": c.get("label"), "players": rows, "real": sum(1 for r in rows if not r["npc"])}
    payload["rosters"] = rosters
    payload["leaders"] = leaders(player_stats, set(stats_by) & {str(r.get("player_id")) for r in real})
    cuts = bundle.get("camp_cuts") or {}
    payload["camp_cuts"] = cuts
    payload["awards"] = bundle.get("awards") if complete else {}
    payload["final_ranking"] = [{"place": i + 1, "code": c, "label": (fs._wjc_country_label(c) if hasattr(fs, "_wjc_country_label") else c)}
                                for i, c in enumerate(bundle.get("final_ranking") or [])] if complete else []
    payload["relegated"] = bundle.get("relegated") if complete else None
    payload["promoted"] = bundle.get("promoted") if complete else None
    payload["history"] = history_payload(session)
    payload["world_ranking"] = world_ranking(session)
    return payload


def leaders(stats: List[Dict[str, Any]], real_ids: set) -> Dict[str, Any]:
    sk = [r for r in stats if str(r.get("position") or "").upper() != "G"]
    gl = [r for r in stats if str(r.get("position") or "").upper() == "G" and int(r.get("gp") or 0) >= 2]

    def slim(r):
        out = {k: r.get(k) for k in ("player_id", "name", "wjc_country", "position", "gp", "g", "a", "pts", "plus_minus", "sog",
                                      "w", "l", "ga", "sa", "sv", "sv_pct", "shutouts", "is_user_prospect")}
        out["npc"] = str(r.get("player_id")) not in real_ids
        if str(r.get("position") or "").upper() == "G":
            out["gaa"] = round(int(r.get("ga") or 0) / max(1, int(r.get("gp") or 1)), 2)
        return out

    return {
        "points": [slim(r) for r in sorted(sk, key=lambda r: (-int(r.get("pts") or 0), -int(r.get("g") or 0)))[:15]],
        "goals": [slim(r) for r in sorted(sk, key=lambda r: (-int(r.get("g") or 0), -int(r.get("pts") or 0)))[:10]],
        "assists": [slim(r) for r in sorted(sk, key=lambda r: (-int(r.get("a") or 0), -int(r.get("pts") or 0)))[:10]],
        "plus_minus": [slim(r) for r in sorted(sk, key=lambda r: -int(r.get("plus_minus") or 0))[:10]],
        "goalies": [slim(r) for r in sorted(gl, key=lambda r: (-float(r.get("sv_pct") or 0), int(r.get("ga") or 0)))[:10]],
    }


# ============================================================ history
def record_history(session: Any, bundle: Dict[str, Any], player_stats: List[Dict[str, Any]]) -> None:
    sy = int(getattr(session, "season_calendar_year", 2025) or 2025)
    year = sy + 1
    hist = list(getattr(session, "wjc_history", None) or [])
    if any(int(h.get("year") or 0) == year for h in hist):
        return
    medals = bundle.get("medals") or {}
    user_lines = [
        {k: r.get(k) for k in ("player_id", "name", "wjc_country", "position", "gp", "g", "a", "pts", "sv_pct")}
        for r in player_stats if r.get("is_user_prospect")
    ]
    awards = bundle.get("awards") or {}
    hist.append({
        "year": year, "season_sy": sy, "host": (bundle.get("host") or {}).get("code"), "city": (bundle.get("host") or {}).get("city"),
        "gold": medals.get("gold"), "silver": medals.get("silver"), "bronze": medals.get("bronze"), "fourth": medals.get("fourth"),
        "final_ranking": list(bundle.get("final_ranking") or []),
        "mvp": awards.get("mvp"), "top_scorer": awards.get("top_scorer"), "best_goalie": awards.get("best_goalie"),
        "best_defenceman": awards.get("best_defenceman"), "best_forward": awards.get("best_forward"),
        "relegated": bundle.get("relegated"), "promoted": bundle.get("promoted"),
        "user_lines": user_lines,
    })
    session.wjc_history = hist[-40:]
    try:
        label = _fs()._wjc_country_label
        bits = []
        if awards.get("mvp"):
            bits.append(f"MVP {awards['mvp'].get('name')} ({awards['mvp'].get('country')})")
        if awards.get("best_goalie"):
            bits.append(f"best goalie {awards['best_goalie'].get('name')}")
        if bundle.get("relegated"):
            bits.append(f"{label(bundle['relegated'])} relegated, {label(bundle.get('promoted') or '')} promoted for {year + 1}")
        mine = [u for u in user_lines if int(u.get("gp") or 0) > 0]
        if mine:
            bits.append("your players: " + ", ".join(f"{u['name']} {u.get('g', 0)}-{u.get('a', 0)}-{u.get('pts', 0)}" for u in mine[:4]))
        notes = list(getattr(session, "notifications", None) or [])
        notes.append({"title": f"World Juniors {year}: awards & final ranking", "headline": f"World Juniors {year}: awards & final ranking",
                      "text": "; ".join(bits) + ".", "body": "; ".join(bits) + ".", "source": "wjc"})
        session.notifications = notes[-180:]
    except Exception:
        _log.debug("WJC wrap-up note failed", exc_info=True)
    # Next year's field: this year's order, the relegated nation drops out, the I-A winner comes up.
    fr = list(bundle.get("final_ranking") or [])
    rk = world_ranking(session)
    new = [c for c in fr if c != bundle.get("relegated")]
    if bundle.get("promoted"):
        new.append(bundle["promoted"])
    if bundle.get("relegated"):
        new.append(bundle["relegated"])
    for c in rk:
        if c not in new:
            new.append(c)
    session.wjc_world_ranking = new


#: Whole tournaments kept so an old bracket, roster or game sheet can be opened again.
ARCHIVE_YEARS = 25
_ARCHIVE_SKIP = ("round_robin_games", "games_today", "tournament_prospects", "camp_cuts", "user_loan_guidance",
                 "upcoming_groups", "upcoming_playoffs", "history", "prospects_stock_snapshot")


def archive_payload(session: Any, payload: Dict[str, Any]) -> None:
    """Keep the finished tournament for good. The live copy is dropped when the season turns."""
    import json
    import zlib

    year = int(getattr(session, "season_calendar_year", 2025) or 2025) + 1
    book = dict(getattr(session, "wjc_archive", None) or {})
    if year in book:
        return
    body = {k: v for k, v in payload.items() if k not in _ARCHIVE_SKIP}
    body.update({"wjc_live": False, "wjc_phase": "complete", "medals_final": True, "year": year})
    book[year] = zlib.compress(json.dumps(body, default=str).encode("utf-8"), 6)
    session.wjc_archive = {y: book[y] for y in sorted(book)[-ARCHIVE_YEARS:]}


def archived_tournament(session: Any, year: int) -> Optional[Dict[str, Any]]:
    import json
    import zlib

    raw = (getattr(session, "wjc_archive", None) or {}).get(int(year))
    return json.loads(zlib.decompress(raw).decode("utf-8")) if raw else None


def history_payload(session: Any) -> Dict[str, Any]:
    fs = _fs()
    label = getattr(fs, "_wjc_country_label", lambda c: c)
    rows = [dict(h, real=True) for h in REAL_HISTORY] + [dict(h, real=False) for h in (getattr(session, "wjc_history", None) or [])]
    table: Dict[str, Dict[str, int]] = {}
    for h in rows:
        for tier in ("gold", "silver", "bronze"):
            c = h.get(tier)
            if c:
                table.setdefault(c, {"gold": 0, "silver": 0, "bronze": 0})[tier] += 1
    medal_table = [{"code": c, "label": label(c), **v, "total": sum(v.values())} for c, v in table.items()]
    medal_table.sort(key=lambda r: (-r["gold"], -r["silver"], -r["bronze"]))
    for h in rows:
        for tier in ("gold", "silver", "bronze", "host", "relegated", "promoted"):
            if h.get(tier):
                h[f"{tier}_label"] = label(h[tier])
    return {"tournaments": list(reversed(rows)), "medal_table": medal_table,
            "saved_years": sorted((getattr(session, "wjc_archive", None) or {}), reverse=True)}
