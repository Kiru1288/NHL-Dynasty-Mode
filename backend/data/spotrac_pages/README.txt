Real NHL contracts, one-time setup (Spotrac blocks the game's automatic download).

1. For each of the 32 teams, open its Multi-Year page in your browser:
     https://www.spotrac.com/nhl/<team-slug>/yearly      e.g. .../nhl/ottawa-senators/yearly
2. Press Ctrl+S, pick "Webpage, HTML only", and save it into THIS folder.
   The default name ("Ottawa Senators Multi-Year.html") is fine.
3. Convert (optional - the game also does this on its own when it sees new pages):
     cd backend
     venv\Scripts\python.exe scripts\build_contracts_bundle.py
   It prints how many teams/contracts it read and which teams are missing.
4. Once it says 32/32 you can delete the .html files here. Everything lives in
   backend\data\nhl_contracts_2026.json and new leagues never go online for contracts.

To refresh contracts later (new season, big trades), save fresh pages here; the file rebuilds automatically.
