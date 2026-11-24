"""Turn saved Spotrac team pages into backend/data/nhl_contracts_2026.json.

1. Save each team's Multi-Year page (https://www.spotrac.com/nhl/<team>/yearly) with
   Ctrl+S → "Webpage, HTML only" into backend/data/spotrac_pages/.
2. From backend/:  venv\\Scripts\\python.exe scripts\\build_contracts_bundle.py
   (The game also rebuilds the file on its own whenever the saved pages are newer.)
3. After it reports 32/32 teams you can delete the saved pages.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(os.path.dirname(BACKEND), "SimEngine"), BACKEND]
os.chdir(BACKEND)

from services.real_nhl_contracts import build_contract_bundle, bundle_path  # noqa: E402

b = build_contract_bundle(write=True)
print(f"Teams: {b['team_count']}/32   Contracts: {b['contract_count']}   Season: {b['first_season_year']}-{(b['first_season_year'] or 0) % 100 + 1:02d}")
if b["missing"]:
    print("Missing pages for:", ", ".join(b["missing"]))
for abbr, rows in sorted(b["teams"].items()):
    top = sorted((v if isinstance(v, dict) else v[0] for v in rows.values()), key=lambda r: -float(r.get("aav_m") or 0))[:2]
    print(f"  {abbr}: {len(rows):>3} contracts   top: " + ", ".join(f"{r['name']} ${r['aav_m']:.3f}M x{r['years_remaining']}" for r in top))
print("Wrote", bundle_path() if b["team_count"] else "(nothing - no saved pages found)")
