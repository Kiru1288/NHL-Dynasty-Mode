# Player dossier and roster audit

## What was missing

| Area | Finding | Change |
| --- | --- | --- |
| Club attribution | The NHL game log exposed the opponent but omitted the player's game-day club. A single season row could hide a midyear trade. | The Performance page groups saved game lines by season, club and competition stage. First and last appearances help distinguish stops. AHL history stays on its own affiliate-tagged table. |
| Movement | Completed trades existed in the league and Legacy Hall records. The dossier lacked a consolidated list. | Trade history merges both sources by trade ID. Roster history records successful manual recalls, demotions, junior moves and waiver dispositions going forward. |
| Ice time | Assignment could raise the player's expected total minutes. PP and PK did not have separate satisfaction scores. | The role calculation no longer inflates expected minutes when assigned. Saved unit, desired unit, role fit, recent seconds and satisfaction appear on Performance and in the special-teams inspector. |
| Morale | A current value could not show the path to it. | A rolling 82-appearance history shows morale, PP and PK satisfaction and the special-teams contribution to morale. |
| Promises | Moving a name on the sheet counted as progress. | PP and PK commitments use recorded seconds in a game. A first-unit commitment needs 60 seconds, a second-unit opportunity needs 30. A higher unit qualifies. Games without usable special-teams time do not consume the window. |
| Roster limits | The assignment desk counted IR rows and locked waiver demotions above 23. | Use the active-player flag and keep waiver confirmation available while over the limit. |

## Reading the numbers

PP fit weights offensive awareness, passing vision and finishing. PK fit weights defensive awareness, stick checking and shot blocking. Both blend 72% skills and 28% overall, with a four-point specialist bonus. Ambition and ego influence the unit a player expects. Rank compares forwards to forwards and defenders to defenders.

Satisfaction starts at 60. A meaningful appearance is at least 65% of the team leader's special-teams time for a first-unit player or 25% for a second-unit player. A shortfall costs four satisfaction points, or seven when a player with a fit deficit greater than four occupies the desired role. A meaningful appearance adds five. Three missed opportunities and satisfaction at or below 48 can trigger a player meeting. Persistent deficits add up to 12 points of trade pressure and 12 percentage points of in-season extension reluctance. Recovery reduces that pressure. These are game tuning choices.

The detailed simulator clocks regulation possessions. Quick games estimate special-teams time from deployment and penalty opportunities. The dashboard averages up to ten recent games where the team leader played at least 15 seconds in that situation.

## Additional analytics

The expanded panel filters by stage and club. Both skaters and goalies get home, road, win, loss, last-five and previous-five splits, first-star counts and peak ice time. Skaters also get even-strength, power-play and shorthanded scoring rates, special-teams usage shares, per-60 rates for goals, assists, shots, individual expected goals, hits, blocks and penalty minutes, takeaway balance, point-game frequency, multi-goal and shotless games, and peak points. Goalies get shot and save rates, workload bands, high-volume save rate, peak saves, goals-against bands, no decisions and saves per appearance.

## Coverage limits

Saved NHL box scores provide the historical breakdowns. Missing games, old morale readings and unlogged assignments cannot be reconstructed reliably. Manual roster history does not cover every automated CPU move. The analytics describe the selected saved games, not an estimate of missing games. Special-teams expectations apply to NHL skaters. Goalies have separate workload concerns.

