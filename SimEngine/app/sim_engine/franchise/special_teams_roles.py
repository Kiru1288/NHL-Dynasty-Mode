"""Special-teams expectations. Only actual, recorded opportunities affect morale."""
from .trade_stability_engine import (_player_ovr, _pos_code, _lines_unit_payload,
                                     _parse_special_team_units, _PP_UNIT_RANK, _PK_UNIT_RANK)

KINDS = {"pp": "power_play", "pk": "penalty_kill"}
PROMISES = {name + "_opportunity": k for k, name in KINDS.items()}


def book(session):
    return getattr(session, "special_teams_roles", None) or {}


def pressure(session, pid):
    record = book(session).get(str(pid), {})
    entity = (getattr(session, "universe_players", None) or {}).get(str(pid), {})
    if entity.get("team_id") is not None and str(entity["team_id"]) != record.get("team"):
        return 0
    return max((r.get("pressure", 0) for r in record.get("roles", {}).values()), default=0)


def profiles(session, team):
    from .storyline_engine import _u_read_numeric
    roster = [p for p in getattr(team, "roster", []) if _pos_code(p) != "G" and not getattr(p, "retired", False)]
    tid = str(getattr(team, "team_id", None) or getattr(team, "id", ""))
    players = {}
    for p in roster:
        pid = str(p.id)
        ovr = _player_ovr(p)
        personality = ((getattr(session, "universe_players", None) or {}).get(pid) or {}).get("personality") or {}
        ambition = float(personality.get("ambition", _u_read_numeric(p, ("ambition",), 50)))
        ego = float(personality.get("ego", _u_read_numeric(p, ("ego",), 50)))
        arch = str(getattr(p, "archetype", "") or "").upper().replace(" ", "_").replace("-", "_")
        def skill(*keys):
            return _u_read_numeric(p, keys, ovr)
        off = (skill("off_offensive_awareness", "offensive_awareness") + skill("pm_passing_vision", "passing")
               + skill("off_finishing", "shot_accuracy")) / 3
        defense = (skill("def_defensive_awareness", "defensive_awareness") + skill("def_stick_checking", "stick_checking")
                   + skill("def_shot_blocking", "shot_blocking")) / 3
        players[pid] = {
            "name": str(getattr(getattr(p, "identity", None), "name", "") or getattr(p, "name", "") or pid),
            "group": "D" if _pos_code(p) in ("D", "LD", "RD", "DEF") else "F",
            "ambition": ambition, "ego": ego,
            "pp": round(off * .72 + ovr * .28 + 4 * any(x in arch for x in ("SNIPER", "PLAYMAKER", "OFFENSIVE", "OFD")), 1),
            "pk": round(defense * .72 + ovr * .28 + 4 * any(x in arch for x in ("SHUTDOWN", "DEFENSIVE", "TWO_WAY", "GRINDER", "DFD")), 1),
        }
    result = {pid: {} for pid in players}
    for k, name in KINDS.items():
        saved = _lines_unit_payload(session, team, name)
        units = _parse_special_team_units(saved, k, _PP_UNIT_RANK if k == "pp" else _PK_UNIT_RANK)
        units = {(q[4:] if q.startswith("NHL_") and q[4:] in players and q not in players else q): u
                 for q, u in units.items()}
        for pid, p in players.items():
            group = [q for q in players.values() if q["group"] == p["group"]]
            rank = 1 + sum(q[k] > p[k] for q in group)
            slots = 3 if k == "pp" and p["group"] == "F" else 2
            drive = (p["ambition"] - 50) * .08 + (p["ego"] - 50) * .04
            want = 1 if rank <= slots and p[k] + drive >= 83 else 2 if rank <= slots * 2 and p[k] + drive >= 75 else 0
            unit = units.get(pid, units.get("NHL_" + pid, 0))
            old = book(session).get(pid, {})
            role = dict(old.get("roles", {}).get(k, {})) if old.get("team") == tid else {}
            peers = [players[q] for q, u in units.items() if q in players and u <= want
                     and players[q]["group"] == p["group"] and players[q][k] + 4 < p[k]]
            blocked = bool(want and (not unit or unit > want))
            weaker = min(peers, key=lambda q: q[k]) if blocked and peers else None
            men = "defensemen" if p["group"] == "D" else "forwards"
            place = "best" if rank == 1 else f"{rank}{'th' if 10 < rank % 100 < 14 else {1: 'st', 2: 'nd', 3: 'rd'}.get(rank % 10, 'th')} best"
            reason = f"The {place} of your {men} for the {'power play' if k == 'pp' else 'penalty kill'}{', and he wants more' if p['ambition'] >= 70 else ''}."
            if weaker:
                reason += f" {weaker['name']} plays there ahead of him and is not as good at it."
            role.update(expected=want, unit=unit, saved=bool(saved), reason=reason,
                        passed_over=bool(weaker), satisfaction=role.get("satisfaction", 60))
            result[pid][k] = role
    return result


def record_game(session, compact, rows):
    from .storyline_engine import _u_push_morale_to_player
    if compact.get("scope") not in ("regular_season", "playoffs", "playoff"):
        return
    data = book(session)
    session.special_teams_roles = data
    entities = getattr(session, "universe_players", None) or {}
    season = getattr(session, "season_calendar_year", 0)
    for tid in (compact["home"], compact["away"]):
        team = (getattr(session, "team_by_id", None) or {}).get(tid)
        if not team:
            continue
        active = {pid: r for pid, r in rows.items() if r["team_id"] == tid and r.get("toi_sec", 0) > 0}
        maxima = {k: max((r[k + "_toi_sec"] for r in active.values()), default=0) for k in KINDS}
        for p in getattr(team, "roster", []) or []:
            pid = str(p.id)
            if pid in active and _pos_code(p) == "G" and pid in entities:
                rec = data.setdefault(pid, {})
                morale = (entities[pid].get("state") or {}).get("morale")
                if morale is not None:
                    rec["history"] = (rec.get("history", []) + [[compact["iso"], morale, None, None, 0]])[-82:]
        for pid, roles in profiles(session, team).items():
            if pid not in active:
                continue
            rec = data.setdefault(pid, {})
            if rec.get("team") != tid:
                rec.pop("roles", None)
            if rec.get("game") == [season, compact["id"]]:
                continue
            rec.update(team=tid, game=[season, compact["id"]], roles=roles)
            delta = 0
            for k, r in roles.items():
                high = maxima[k]
                secs = int(active[pid][k + "_toi_sec"])
                if high < 15:
                    continue
                history = (r.get("seconds", []) + [secs])[-10:]
                target = .65 if r["expected"] == 1 else .25
                share = secs / high
                enough = share >= target
                short = bool(r["expected"] and not enough)
                change = (-7 if r["passed_over"] else -4) if short else 5 if enough else 0
                sat = min(100, max(0, r["satisfaction"] + change))
                if not r["expected"] and not enough:
                    sat = max(60, sat - 2)
                streak = r.get("shortfall", 0) + 1 if short else max(0, r.get("shortfall", 0) - 2)
                stress = min(12, (streak - 4) * 2) if streak >= 5 and sat < 50 else 0
                r.update(seconds=history, avg=round(sum(history) / len(history)), satisfaction=sat,
                         shortfall=streak, pressure=stress, last=secs)
                delta += (-.65 if r["passed_over"] else -.35) if short else .35 if enough else 0
                for promise in getattr(session, "universe_promises", []) or []:
                    if (promise.get("status") != "active" or str(promise.get("player_id")) != pid
                            or PROMISES.get(promise.get("type")) != k):
                        continue
                    unit = int(promise.get("target_unit") or 2)
                    remaining = int(promise.get("games_remaining", 0) or 0)
                    if remaining <= 0:
                        continue
                    promise["games_remaining"] = remaining - 1
                    promise["required_progress"] = 1
                    promise["observed_seconds"] = promise.get("observed_seconds", 0) + secs
                    if secs >= (60 if unit == 1 else 30) and (not r["saved"] or 0 < r["unit"] <= unit):
                        promise["progress"] = 1
                        promise["games_remaining"] = 0
            entity = entities.get(pid)
            if entity:
                state = entity.setdefault("state", {})
                state["morale"] = round(min(100, max(0, float(state.get("morale", 55)) + delta)), 2)
                _u_push_morale_to_player(session, pid, state["morale"])
                for k, r in roles.items():
                    state[k + "_satisfaction"] = r["satisfaction"]
                rec["history"] = (rec.get("history", []) + [[compact["iso"], state["morale"],
                                  roles["pp"]["satisfaction"], roles["pk"]["satisfaction"], round(delta, 2)]])[-82:]


def request_for(session, pid):
    record = book(session).get(str(pid), {})
    if not record:
        return ""
    team = (getattr(session, "team_by_id", None) or {}).get(record.get("team"))
    if not any(str(p.id) == str(pid) for p in getattr(team, "roster", []) or []):
        return ""
    roles = record.get("roles", {})
    candidates = [(r["satisfaction"], k) for k, r in roles.items()
                  if r.get("expected") and r.get("shortfall", 0) >= 3 and r["satisfaction"] <= 48
                  and not any(str(p.get("player_id")) == str(pid) and p.get("status") == "active"
                              and PROMISES.get(p.get("type")) == k for p in getattr(session, "universe_promises", []) or [])]
    return min(candidates)[1] if candidates else ""

