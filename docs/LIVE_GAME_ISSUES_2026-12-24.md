# Live game: issue list, 24 Dec 2026

## Where this stands (24 Dec 2026, evening)

This started as a review. The game code has since been changed. The text below this section is the original review, so it describes the game **before** the fixes.

**Built and checked in recorded games**

- Rushes: breakaways, 2 on 1s and 3 on 2s are recognised by attackers, defenders and the goalie.
- Chances: the season engine still decides roughly how many, and who shoots. Live play picks when and how. Over 440 watched and 440 simulated games, goals, shots and wins matched within normal luck.
- Whistles, refs, penalties and faceoffs are shown with their reason, at the moment they happen.
- Your numbers, jerseys, logos, arena and retired numbers are used.
- Pregame film, matchup and lineups, intermissions, goal replays, overtime, shootout board, final screen.
- Leaving mid-game is gone. You can sim to the end. The result saves itself.
- Playoff games can be coached live from the bracket, with playoff overtime, and the bracket keeps that exact result.

**Added since, and checked**

- Defencemen skate backwards against a rush and hold a closer gap.
- Power plays use both units. Four-defenceman kills are gone.
- A screen to pick shooters when a shootout starts.
- Penalty shots, coach's challenges, club goal songs and an arena announcer.
- Playoff event pop-ups after a live playoff game.
- Outdoor games in the live rink, with snow and set-back stands.
- A failed save at the final horn: it says so, and "Save again" works.
- A real 82-game season that goes on into live playoff games.
- Players no longer get stranded at the bench when a change is called off.

**Not good enough yet**

- Who takes a shot is still the engine's choice, so 67 of 100 open looks in the slot still do not become a shot.
- 27 of 100 entries still leave the carrier more than 15 ft.
- Power plays shoot less for their time in the zone than five on five.

**Not checked**

- Every single item number below. Only the areas listed above were checked.

The full list, item by item, with before and after numbers, is in [LIVE_GAME_ERRORS_FROM_RECORDING_2026-12-24.md](LIVE_GAME_ERRORS_FROM_RECORDING_2026-12-24.md).

Review only. No code was changed.

Replaced by `LIVE_GAME_PERFECTION_STANDARD.md`, which is longer and more up to date.

**Source:** `Recording 2026-12-24 134217.mp4` (110 s, VGK at OTT, 1st period 18:53 to 14:23), the live game code, and one period played in each of three test leagues.

- **Seen** = on screen in your clip
- **Code** = found in the code, not seen in the clip
- **Measured** = counted in the test periods

## A. Wrong facts on the ice

| # | Issue | How we know | Cause |
|---|---|---|---|
| A1 | Jersey numbers are made up. Eichel wears 13 (his is 9), Marner 78 (93), Stützle 62 (18), Sanderson 74 (85), Theodore 6 (27) | Seen | The import saves the real number as `sweater_number`. The live game only looks for `jersey_number`, finds nothing and invents one (`sweater_numbers.py`, `real_nhl_roster_importer.py:2075`) |
| A2 | You can't tell a left shot from a right shot. Side-on, both are drawn with the stick in almost the same place | Seen, and redrawn on its own | The shooting hand on file is right. The drawing is the problem (`pixelSkaters.js`, `skeleton`) |
| A3 | Skating backward or poke checking, the arms cross and the wrong hand is on the stick | Redrawn on its own | The free hand is placed on the wrong side of the body in those two poses |
| A4 | Facing you, the stick breaks into pieces. Facing away, it disappears | Redrawn on its own | Stick is too thin and hidden behind the body |
| A5 | Every goalie catches with the left hand | Code | Fixed in `goalieSkeleton` |
| A6 | Every player has the same skin tone and the same face | Code | One fixed colour in `makeKit` |

## B. Skips

| # | Issue | How we know | Cause |
|---|---|---|---|
| B1 | The clock jumps 8 times in 110 s. 173 of the 270 game seconds are never shown | Seen | "Broadcast cut" is the default and skips any gap of 6 s or more (`liveReel.js`) |
| B2 | Skips land in the middle of a play, such as 17:37 to 16:50 and 14:56 to 14:26 on the power play | Seen | It only looks at the time to the next shot, not whether the play is over |
| B3 | The high-sticking penalty is never shown. The picture cuts from play to players already lined up | Seen, 15:23 to 15:17 | The cut starts too late, and the penalty is announced after the faceoff |
| B4 | Faceoffs after a whistle are skipped, so a whistle is followed by a random new play | Seen, 18:53 to 18:40 and 16:24 to 15:44 | Faceoffs are not on the "worth showing" list |
| B5 | A striped purple screen covers the rink on each skip and says only the time | Seen | No reason or recap is given |

## C. Gameplay

| # | Issue | How we know | Cause |
|---|---|---|---|
| C1 | The puck slides almost the whole rink with nobody near it (17:46 to 17:41) | Seen. Measured: about 14 times a period the puck is alone for 2.5 s or more | Loose pucks slide too far and players react late |
| C2 | Passing looks random. About 460 passes a period, and 70 to 76% connect | Measured | Too many short passes with no plan behind them |
| C3 | Offside, icing and goalie freezes are only called when the next planned shot is more than 11 s away. The same play is whistled one time and ignored the next | Code, `live_hockey.py:1496` | The whistle is switched off to protect the script |
| C4 | Offside isn't checked when the puck is dumped in. There is no delayed offside and no tagging up | Code, `live_hockey.py:1528-1545` | Only carries and passes over the line are checked |
| C5 | "Out of play" whistles with no puck leaving the rink. Stützle's shot goes at the goalie, then it is called out of play | Seen, 16:24 | The whistle is scripted after a missed shot and the puck is not shown leaving |
| C6 | Players clump, with four to six men on top of each other in front of the net | Seen, 15:34 to 15:25 | Weak spacing |
| C7 | Two men on the same team stand in the same spot | Seen, 18:38 (Coghlan and Wotherspoon) | Weak spacing |
| C8 | The setup and the shot do not connect | Seen | Shots are decided first and the play is filled in around them |

## D. Presentation

| # | Issue | How we know |
|---|---|---|
| D1 | No referees or linesmen exist anywhere: no arm up, no puck drop, no escort to the box | Seen, Code |
| D2 | A whistle is one quiet half-second beep, a small tag and a line of text. Players drift | Seen, Code |
| D3 | A penalty gets one tiny yellow tag. No player shown, no signal, no reason, no power play graphic | Seen |
| D4 | No pregame show. There is one card with two team codes that closes after 9 s: no arena, starting lineups, goalie matchup, keys to the game or anthem | Code |
| D5 | Captions are wrong or stale. "Hill holds on" stays up for about 9 s while play continues. "Rubbed out along the boards" is a hit in open ice. "Nobody with him" has a defender on him | Seen |
| D6 | Filler lines with no meaning: "Every team has its storylines.", "Bold, I like it." | Seen |
| D7 | Typo: "with the the give-and-go" | Seen |
| D8 | The momentum bar says "OTT pushing" while Vegas is on a power play | Seen |

## E. Logos, jerseys and arena

| # | Issue | How we know |
|---|---|---|
| E1 | No team logo anywhere: not on the scoreboard, centre ice, boards, jerseys or intro. Three-letter codes are used instead | Seen, Code |
| E2 | Jerseys made in Franchise Identity are never used. The live game only receives two team colours | Code, `_team_card` in `player_tracking_sim.py` |
| E3 | Stripes, shoulders, sleeves, number colour, third jerseys and custom crests are all dropped. Pants and gloves are fixed colours, and away teams always wear plain white | Code, `makeKit` |
| E4 | The arena you built is never used: name, shape, seat colours, ice tint, centre ice logo, banners, scoreboard | Code, `pixelRink.js` |
| E5 | Every rink has the same made-up ads and the same crowd | Seen |

## F. Screen and controls

| # | Issue | How we know |
|---|---|---|
| F1 | You can leave and throw the game away from the Game panel, and again from the final screen ("Discard & leave"). Both let you replay a loss | Code |
| F2 | "Sim to end" is buried in the Game panel between settings | Code |
| F3 | Special teams is two switches with two choices each. You can't pick who plays; the game refuses power play and penalty kill units. Your plan also starts as "balanced", which is not one of the choices, so neither switch is lit | Code, `player_tracking_sim.py:4679` |
| F4 | The Game panel mixes box score, big plays, language, name tags, viewing mode, replays, sim and leave | Code |
| F5 | Coaching is spread over five tabs, two buttons, a bell and a side strip. Nothing shows your current plan at a glance | Seen, Code |
| F6 | Orders only start at the next whistle or line change, and only small print says so | Code |
| F7 | Name tags cover players and the boards. Tags for players off screen pile up at the edge | Seen, 17:45 |
| F8 | Shift timers, line labels and event tags are too small to read | Seen |

## Suggested order

1. **Quick, clear wins:** real numbers (A1), leaving removed and Sim to end made obvious (F1, F2), logos (E1), the typo (D7).
2. **Trust the picture:** skips (B), whistles (C3 to C5), captions (D5 to D8).
3. **Your team, your building:** jerseys and arena (E2 to E5), stick hands and faces (A2 to A6).
4. **The show:** referees, whistle and penalty presentation, pregame show (D1 to D4).
5. **Coaching screen:** one clear control screen, with real power play and penalty kill units (F3 to F8).
6. **The hockey:** loose pucks, passing, spacing, shots that grow out of the play (C1, C2, C6 to C8). This is the biggest and riskiest part.

## Not checked

Goals and replays, intermissions, overtime, the shootout, the phone layout, and the coaching panels on screen (read from the code only).

Later rounds are recorded in [the recording errors list](LIVE_GAME_ERRORS_FROM_RECORDING_2026-12-24.md), last section.
