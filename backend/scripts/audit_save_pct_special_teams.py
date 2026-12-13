"""Sim a stretch of season and check SV% / PP% / PK% accounting league-wide.

Invariants checked per club:
  * team SV% == goalie saves / goalie shots against
  * goalie saves + goalie GA == goalie shots against
  * standings GA - goalie GA == empty-net goals against
  * PP% == PPG / PPO and PK% == 1 - PPGA / times shorthanded
League-wide:
  * sum PPG == sum PPGA and sum PPO == sum times shorthanded
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
for p in (str(BACKEND), str(ROOT / "SimEngine" / "app"), str(ROOT / "SimEngine")):
    if p not in sys.path:
        sys.path.insert(0, p)

from services import franchise_sim  # noqa: E402


def _i(v) -> int:
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def main(days: int = 30) -> int:
    t0 = time.time()
    session = franchise_sim.start_franchise(
        team_query="Ottawa Senators",
        head_coach_name="Audit",
        coach_archetype="balanced",
        seed=5150,
        player_universe="generated",
        games_per_team=82,
    )
    franchise_sim.advance_franchise_bulk(session, mode="days", count=days, auto_resolve_decisions=True)
    print(f"simmed {days} days in {time.time() - t0:.0f}s, cursor {session.calendar_cursor}")

    # Shootout winners are stripped from the box (_slot_stat_score), so neither
    # standings GA nor goalie GA carry them; the only legitimate gap is empty-net goals.
    rows = franchise_sim._build_team_analytics_rows(session)

    problems = 0
    tot = {"ppg": 0, "ppga": 0, "ppo": 0, "opp_ppo": 0}
    played = [r for r in rows if _i(r.get("gp")) > 0]
    for r in played:
        tid = r["team_id"]
        sa, ga_g = _i(r.get("sa")), _i(r.get("ga_goalie_sum"))
        sv = r.get("sv_pct")
        exp_sv = round((sa - ga_g) / sa, 4) if sa else None
        if sv is not None and exp_sv is not None and abs(float(sv) - exp_sv) > 0.00051:
            problems += 1
            print(f"  {tid}: SV% {sv} != saves/SA {exp_sv}")
        gap = _i(r.get("ga")) - ga_g
        explained = _i(r.get("en_goals_against"))
        if gap != explained:
            print(f"  {tid}: GA {r.get('ga')} - goalie GA {ga_g} = {gap}, empty-net GA = {explained}")
            problems += 1
        ppg, ppo, ppga, opp = (_i(r.get(k)) for k in ("ppg", "ppo", "ppga", "opp_ppo"))
        for k, v in (("ppg", ppg), ("ppo", ppo), ("ppga", ppga), ("opp_ppo", opp)):
            tot[k] += v
        if ppo and abs(float(r.get("pp_pct") or 0) - ppg / ppo) > 0.00051:
            problems += 1
            print(f"  {tid}: PP% {r.get('pp_pct')} != {ppg}/{ppo}")
        if opp and abs(float(r.get("pk_pct") or 0) - (1 - ppga / opp)) > 0.00051:
            problems += 1
            print(f"  {tid}: PK% {r.get('pk_pct')} != 1-{ppga}/{opp}")
        if ppg > ppo and ppo:
            problems += 1
            print(f"  {tid}: more PP goals ({ppg}) than opportunities ({ppo})")

    print(f"clubs with games: {len(played)}")
    print(f"league PPG {tot['ppg']} vs PPGA {tot['ppga']}; PPO {tot['ppo']} vs times shorthanded {tot['opp_ppo']}")
    if tot["ppg"] != tot["ppga"] or tot["ppo"] != tot["opp_ppo"]:
        problems += 1
        print("  league special-teams totals do not balance")
    sample = sorted(played, key=lambda r: -_i(r.get("sa")))[:5]
    for r in sample:
        print(
            f"  {r['team_id']}: GP {r.get('gp')} GA {r.get('ga')} goalieGA {r.get('ga_goalie_sum')} "
            f"EN {r.get('en_goals_against')} SA {r.get('sa')} SV% {r.get('sv_pct')} "
            f"PP {r.get('ppg')}/{r.get('ppo')} PK {r.get('ppga')}/{r.get('opp_ppo')}"
        )
    print("PROBLEMS", problems)
    return problems


if __name__ == "__main__":
    sys.exit(1 if main(int(sys.argv[1]) if len(sys.argv) > 1 else 30) else 0)
