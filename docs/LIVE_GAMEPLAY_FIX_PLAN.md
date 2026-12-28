# Live gameplay: what is wrong and how to fix it

**Built.** This started as a review. The fixes are now in the code, using the recommended answer for each decision in section 10. Nothing has been committed.

How to read it:

- Each issue in sections 2 and 3 describes the game **as it was**. The line under it says what was done.
- Section 7 has the numbers before and after.
- Section 12 lists extra problems found while building.
- **Section 13 lists what is still open or below target.**

**Sources**

- The review and all figures under "Before" come from the old code.
- The clip: `Recording 2026-12-23 183731.mp4`, 64 s, DAL at OTT, 1st period 19:53 to 17:51. Times like `[12.5s]` are positions in that clip.
- The code: `backend/services/live_play.py`, `backend/services/live_motion.py`, `backend/services/player_tracking_sim.py`, `frontend/src/screens/SimTracker.js`.
- Also read this time: `SimEngine/app/sim_engine/engine.py`, where the shots are created.
- Third pass: special teams, overtime, shootouts, coaching orders, tactics, booth, stats, controls and speed. That is section 3, K to Q. Section 11 lists what was and was not checked.
- Fourth pass: how players read, react, pass, shoot and differ from each other. That is section 3, S. It uses 12 games from 6 seeds, plus 6 more for follow-up checks.
- Measurements: full live games run headless on copies of the repo. Section 1 uses 6 games from one seed. Section 2 uses 8 games from four seeds, and two of those are probably the same games as in section 1. They show how often each problem happens outside this one clip. Treat them as good estimates, not exact league averages. The third pass has its own sample sizes, given beside each result.
- Fifth pass: speed and look compared with real NHL tracking numbers. That is section 4.16. It uses 4 games from 4 seeds.
- Eighth pass: score, urgency and momentum. That is sections 3 V and 4.18. It uses 320 games for shots and 8 full live games for movement.
- Seventh pass: whether each position does its job, and the styling. That is sections 3 T, 3 U and 4.17. It uses 4 games, the clip and the live screen's code.
- Sixth pass: why every player plays the same. That is S12 and S13. It uses 4 new leagues and 8 test games.

Each issue is marked:

- **Confirmed**: seen in the clip or measured, and the code that causes it was found.
- **Likely**: seen, and the code fits, but the exact trigger for that moment was not traced.

---

## 1. The short version

The players are not really playing hockey. They are killing time until a shot that has already been decided.

**Read section 2 first.** It covers the 14 causes underneath everything else. Section 3 lists the visible problems they create.

The engine decides the whole game first: who shoots, when, and what happens. The live view then has to put the right player in the right spot at the right second. Everything between two shots is filler. That is why the setup looks disconnected from the shot: **the setup does not cause the shot.**

That design can stay. It protects your results, stats and saves. What has to change is how the time between shots gets filled.

The five biggest visible problems:

| # | Cause | What you see |
|---|---|---|
| 1 | The next shooter is steered to his shooting spot even while his team is defending | A defenceman cherry-picks at the far blue line while his team defends with four |
| 2 | Shots are released by the clock, not by the play | Players alone in the slot skate away from the net, or circle on the wall for seconds |
| 3 | Players chase spots on the ice, not opponents, lanes or space | Clumps, nobody in front of the puck carrier, no real rush, cycle or forecheck |
| 4 | Physics runs 4 times a second and is sent twice a second | Passes blink across the ice and go through sticks; the puck goes through the net |
| 5 | Line changes only look at where the puck is, not whether leaving is safe | Three forwards leave during their own attack |

### Coaching buttons that do not work

These are separate from the hockey itself. They are plain bugs, small to fix, and they affect your games now. Details are in section 3, K.

| Button | What really happens |
|---|---|
| **Shorten bench** | **Nothing.** The fourth line and third pair play exactly as much as before |
| **Next line: 1st line** | The first line came out for only **9%** of the shifts it was ordered for |
| **Timeout** | The rested top unit came out only **5%** of the time |
| **Next line: 2nd, 3rd or 4th** | Works, but always drags the first defence pair out too |
| **Fire away** | Does not add shots, and slightly lowers chance quality |
| **Pull goalie** | The other team shoots at an empty net and **72% of shots on target are "kept out"** by nobody |

### Why it feels boring

Every player runs the same small set of rules, and the ratings barely touch those rules. Details are in section 3, S.

| What you notice | What the numbers say |
|---|---|
| Everyone plays the same | The best-handed forwards pass on 73% of touches, the worst on 74%. Both hold the puck 1.8 s |
| Talent gets lost | A sniper's shot and a playmaker's vision are averaged into the same number (S12) |
| A perfect team barely looks different | Best possible against worst possible: both win the puck back equally often, 972 to 971 |
| Skill does not beat anyone | The best hands get past a defender 25% of the time, the worst 23% |
| Open men do not get the puck | A teammate open in the slot gets it 19% of the time |
| Open shooters do not shoot | Open in the slot, they shoot on 31% of decisions and keep it on 62% |
| Passes look pointless | 28% are forced by the line-change code, and 21% go straight back to the last passer |
| No flair | No trick plays exist. "Deke" is only a label added after the shot |

### Why they do not play their positions

Players are given **places, not jobs**. Section 3, T.

| What you notice | What the numbers say |
|---|---|
| Players float and look lost | They are more than 15 ft from where they were told to be **50%** of the time |
| Nobody finishes a play | Each forward is handed a new job **22 times a minute** |
| Nobody goes to the net | Someone is there only **29%** of the time |
| No urgency when losing | Shot share barely moves when a team trails: about 50.6%, against about 55% in the NHL |
| Momentum means nothing | It only moves a bar and the crowd. No player reacts to it (section 3, V) |

### Why it looks like a diagram, not a game

Players are circles and squares, they blur when they move, and there is no pixel art on the ice. Section 3, U lists the styling problems. Section 4.17 describes the pixel cartoon look to build.

### Why it does not look like the NHL

Details, sources and the full plan are in section 4.16.

| What you notice | What the numbers say |
|---|---|
| Passes flash by | "4x" is really 2.4 times true speed. "1x" is slow motion, at 0.6 |
| Nobody looks fast | Top speed is 17 mph for nearly everyone. The NHL average is about 22 |
| Players float around with the puck | Forwards hold it 2.2 s. In the NHL it is 1.27 s |
| It feels too calm | A skater has the puck 62% of the time. In the NHL it is roughly 36% |
| Everything looks small and flat | The whole rink is always shown, and players are dots with no direction |

### What the measurements say

| Measure (6 games) | Result | Why it matters |
|---|---|---|
| Pass completion | **97.6%** (4,633 of 4,749) | Passing has no risk, so no tension |
| Passes intercepted | **0.5%** (23) | 630 passes (13%) had a defender within 2.6 ft of the lane |
| Passes shorter than one sent frame | **53%** | Over half of all passes barely exist on screen |
| Shots shown that the engine never scheduled | **97 per game** | Next to 122 real attempts per game; none can hit the goalie or count |
| Time carrying the puck in the slot with nobody within 7 ft | **114 s per game** | These should be shots |
| Next shooter up ice while his team defends its own zone | **27%** of that time | The cherry-picking bug |
| Neutral-zone carries with no defender in front within 25 ft | **59%** | No gap control |
| Loose puck with nobody within 25 ft | **27%** of loose-puck time | Nobody reads or races for the puck |
| Centre more than 8 ft from the dot at puck drop | **18%** of centres | Draws taken against nobody |
| A team short a skater because of a change (5-on-5) | **7%** of the time, 29% of it with the puck in its own zone | Bad changes |
| Whistles blown because the script ran late | **6 in every game** | 6 is the hard cap; it was reached every time |
| Puck snapped more than 15 ft to the shooter | **about 3 per game**, median snap 43 ft | Teleporting puck |
| Hits | **about 2 per game** | An NHL game has dozens |
| Offsides | **0 in 6 games** | Players are pinned at the line, so it cannot happen |

---

## 2. Under the surface: the 14 deep causes

Section 3 lists what you can see. This section is why it happens. Fixing the visible list without these will only move the problems around.

Measured on **8 full games** (4 seeds, 2 games each). The main percentages were similar in all four seeds unless noted.

### Layer 1: What the engine hands over

**R1. The engine has no possessions, only shots.** *Confirmed. Root cause.*

> **Left as is.** Decision 4A: the engine still hands over shots only. The new hockey layer plays real possessions around them.

- For each even-strength attempt, `_simulate_segment` in `engine.py` picks a team by weighted coin flip, then a shooter, a chance type and a result. It never records a breakout, entry, pass, turnover, rebound or who had the puck before.
- The next even-strength shot belongs to the **other team 47%** of the time, whatever just happened. Pressure cannot build, because nothing remembers that a team was pressing.
- So there is no real "setup" anywhere in the data. The live view has to invent one, and today it invents skating.

**R2. Even-strength shots are never less than 12 seconds apart.** *Confirmed. Root cause.*

> **Left as is.** Decision 4A: the 12 second floor in the engine stays, because changing it moves scoring everywhere. Shot times can slide by about 6 s so the rhythm is no longer mechanical.

- The wait between them is `max(12.0, ...)`. In 901 gaps, **none** was shorter and **35% were exactly 12.0 seconds**.
- Real hockey comes in bursts: shot, rebound, scramble, point shot. This engine cannot produce that at even strength. It can only do quick rebounds on the power play.
- About **20 times a game** the next shot is exactly 12 seconds later *by the other team*. The view has 12 seconds to win the puck, cross the rink, set up and shoot. That is where many rushed plays come from.

**R3. "Rebound" shots have no rebound.** *Confirmed.*

> **Partly done.** Rebound chances start from a loose puck or a scramble near the net. A true second shot within a second still needs the engine change in R2.

- 29 even-strength `REBOUND` chances were found. Only **4** followed a save on the same team, and even those came at least 12 seconds later.

### Layer 2: Facts the engine provides and the view ignores

**R4. The passes you see are not the assists on the scoresheet.** *Confirmed. Critical.*

> **Done.** The play before a goal runs through the real assisters, in order.

| 47 assisted goals in regulation | |
|---|---|
| Last pass on screen came from the primary assister | **6 (13%)** |
| No pass to the scorer in the 6 seconds before the goal | **25 (53%)** |
| Last pass came from someone who got no assist at all | **10 (21%)** |

- Cause: `live_play.py` never reads `assist_ids`. The engine already says who set up the goal, and the play ignores it.

**R5. Rush chances are shown wrong.** *Confirmed. High.*

> **Done.** Odd-man rushes come only from the play itself, and the label says "Breakaway" only when the skater is truly alone.

- The engine tags a rush `gap_held` when the defence handled it. That was **79%** of rush chances.
- `PlaySim` turns on odd-man rush behaviour for anything with "RUSH" in its name and never checks the tag. At least 71% of the rushes shown that way should have been defended ones.

**R6. Screens and blocks do not match.** *Confirmed. High.*

> **Done.** A screened shot puts a real forward in front of the goalie. The blocker is a defender who is in the lane.

- A "screened" shot had an attacker in the lane **33%** of the time. An ordinary shot had one 25% of the time. You cannot tell them apart.
- For **28%** of blocked shots, the credited blocker was more than 6 ft from the shooting lane.

### Layer 3: The director fixes the contest

**R7. Defenders are switched off for much of the game.** *Confirmed. Critical.*

> **Done.** The switch that turned defenders off is gone. Every contest can be won by either side; a due shot only tilts the odds.

- `_steal_p` returns exactly **0** for the defending team when a shot is within 9 seconds, or whenever `_final_approach()` is on. That approach mode covers **46%** of play before scheduled shots.
- Overall, winning the puck is **impossible during 39% of all puck carrying**.
- A checker is within stick reach for about 11 minutes a game. In **36%** of that time he cannot win it, whatever his skill.
- This is why pressure looks fake. The checker is there, and the code says no.

**R8. Loose pucks are tilted too.** *Confirmed. High.*

> **Done.** Loose pucks are real races, decided by distance, speed and strength.

- When the script is in a hurry, the other team cannot pick up a loose puck unless it is almost on their skates (1.2 ft instead of 2.6 ft). That covers **29%** of loose-puck time.
- The next shooting team wins loose pucks about 59 to 41. The other team also gives pucks away on purpose: `_decide` has a scripted bobble toward the nearest opponent.

**R9. Pucks pass through defenders.** *Confirmed. Critical.*

> **Done.** The puck is checked along its whole path 20 times a second.

- Following each pass along its whole path gives about **154 defender contacts a game**. The game notices **11%** of them, because it only checks four times a second.
- The rest are never rolled for. **This is a main reason 97.6% of passes connect.**

### Layer 4: Finished work that is not running

**R10. The play library exists, but the live game never uses it.** *Confirmed. Critical.*

> **Done.** New play library in `live_plays.py`, used on every possession.

- `live_motion.py` has about 600 lines of named hockey: D-to-D, wheel, rim, reverse and stretch breakouts; wide, middle, drop-pass, dump and chip entries; offensive-zone patterns; offsides; delayed penalties; hits on retrievals.
- All of it is reached through `_buildup()`. With `live_mode = True`, normal play takes the other branch. Calls in 8 games: **zero**.
- So offsides are not just rare. **The code that creates them is unplugged.** So is the tactic logic that favoured dump-ins on a hard forecheck.
- Do not simply switch it back on: it draws fixed routes and does not react to defenders. Use it as the source for the new play library.

**R11. Defensive and physical ratings do nothing on the ice.** *Confirmed. High. Easy first fix.*

> **Done.** Defence, stick, strength, checking and fatigue all feed contests, speed and reactions.

- `_traits` calculates a defensive rating (`diq`) and then leaves it out of what it returns. `_poke_checks` asks for it, gets nothing and uses 0.5 for everyone. **Your best shutdown defenceman checks exactly like your worst.**
- `phys` is returned but never used.
- Fatigue and momentum never reach on-ice movement. A player 60 seconds into a shift skates like a fresh one.

### Layer 5: What each moment looks like

**R12. Shooters are nearly standing still.** *Confirmed. High.*

> **Done.** Shots are released in stride when the look is there.

- Median shooter speed at release is **2.6 ft/s**. The average skater moves at about 11.5 ft/s.
- Nobody shoots in stride, because the shooter reaches his spot early and waits for the clock.

**R13. The goalie is never beaten by movement.** *Confirmed. High.*

> **Done.** The goalie has to travel. He sets, slides, drops and covers.

- At release he is typically **0.1 ft** from the perfect line between puck and net. Nine times in ten he is within about 0.6 ft.
- So a cross-ice pass opens nothing, and goals look like the puck going through a goalie who was in the right place.

**R14. Possessions have no shape.** *Confirmed. High.*

> **Done.** Breakout, entry, set-up, chance, recovery: each possession has a play with phases.

- Median passes per possession: **1**. Possession changes about 190 times a game.
- **53%** of zone entries have no defender within 12 ft of the puck.
- Each skater gets a new target about 50 times a minute, roughly every 1.2 seconds, and makes about 3.6 near U-turns a minute.

### How these connect

```
Engine makes isolated shots (R1, R2)
   -> the view has gaps to fill and no story to fill them with
      -> so it forces the next shot to work (R7, R8)
         -> so defending is fake, and passing has no risk (R9)
            -> so players do not need plays, and the play library stayed unplugged (R10)
               -> so shots, goalies and assists do not match the play (R4, R12, R13)
```

### The same clip, frame by frame

I went back through eight stretches at 5 frames a second.

| Clip time | What happens | Cause |
|---|---|---|
| 9.4 to 10.4 s | Dallas wins the draw, but the puck sits loose by the circle for about half a second with five players nearby | R7, R8, G2 |
| 10.0 to 15.0 s | Spence leaves his own zone mid-defence and waits 100 ft away. The pass that finds him crosses the whole neutral zone untouched | A1, R9 |
| 12.0 to 13.0 s | Hintz's shot crosses in front of the goalie to the far side. He does not react to it as a shot | R13, A6 |
| 21.8 to 22.8 s | Halliday carries out with Hintz and Hryckowian right beside him. Neither makes a play on the puck | R7 (likely) |
| 24.4 to 24.8 s | Pinto and Eklund swap the puck while almost touching, with three Dallas players in the same small area | R14, E1 |
| 38.0 to 39.4 s | Draw, point, pass, net front, rebound in 1.4 s of video. The best sequence in the clip, and it goes by too fast to read | I1 |
| 47.0 to 48.4 s | Greig takes a draw with no opponent. Sanderson then skates from the point straight into the crowd in the circle | G1, E1 |
| 55.8 to 57.6 s | Nelson carries from centre to the slot. No Dallas teammate is ahead of him or wide, and Spence backs up within a few feet and never challenges | R7 (likely), E3 |

### Seen in the code, not yet seen on screen

- **A coaching order during a rush can leave the wrong play running.** `_rebuild_after_change` swaps in the new next shot, but `PlaySim.odd` was set from the old one and is not updated. Test this when Phase 1 starts.

---

## 3. Every visible issue

### A. The script controls the players

**A1. The next shooter leaves the play to wait for his shot.** *Confirmed. Critical.*

> **Done.** The shooter plays like everyone else until his team has the puck and the final play starts.

- `[10.0s to 15.0s]` Dallas has the puck deep in Ottawa's zone. Spence, an Ottawa defenceman, leaves, skates to the far blue line and stands there for several seconds. Ottawa defends 4 on 5. A long pass finds him, he stops at the line, waits, and takes a point shot at `[16.5s]`.
- Cause: `live_play.py:654`. `virtual_seg` sets `vs["pre"]` for the shooter whenever he does not have the puck. It never checks that his team has possession. For non-slot chances such as point shots it starts straight away. `live_motion.py:2291` then sends him, only capping him at the blue line so he stays onside.

**A2. Open players in the slot do not shoot.** *Confirmed. Critical.*

> **Done.** Open in the slot he shoots or moves it at once.

- `[0.5s to 1.5s]` Cozens has a rebound beside the net and skates away toward the faceoff dot.
- `[30.5s to 32.5s]` Eklund, Halliday and Pinto pass around the slot and crease. The puck slides through and leaves the scoring area.
- Cause: a shot only counts when the engine scheduled it. `_open_look` refuses when the real shot is close, and `_carrier_target_raw` tells the shooter to work the half wall when he is early.

**A3. The shooter stalls until his time comes.** *Confirmed. High.*

> **Done.** No stalling. The shot time slides instead.

- `[49.5s to 52.3s]` Greig circles on the wall with Buium beside him. Nobody takes the puck and he has no plan. Then he shoots.
- `[15.0s to 16.5s]` Spence stands still at the point with nobody near him.
- Cause: the "too early" branches in `_carrier_target_raw` move him in small circles. `_steal_p` returns 0 for the defending team in the last 9 seconds before a scheduled shot, and for the whole final approach, so **defenders are not allowed to win the puck** (R7).

**A4. The puck teleports to the shooter.** *Confirmed by measurement. High.*

> **Done.** 0 puck jumps over 3 full games.

- When time runs out, `_release(forced=True)` puts the puck directly on the shooter's stick. 8% of shots are forced.

**A5. Fake whistles.** *Confirmed. High.*

> **Done.** Whistles come only from something on the ice: offside, icing, a covered puck, a goal, a penalty or a puck over the glass.

- `[34.0s]` "Out of play" is called while the puck is sliding across open ice.
- Cause: `substep` requests a reset when it cannot reach the next shot in time. `_live_reset` then blows it dead, puts the draw in the attacking zone and **forces the shooting team to win it**.

**A6. Fake shots.** *Confirmed. High.*

> **Done.** Unscheduled shots are gone. A fake is now a real fake that can freeze a defender.

- `[12.5s]` "Hintz rips one, off the end boards." It never appears in the shot count.
- Cause: `_open_look` invents shots that must miss or be blocked. At 97 per game they nearly double the shooting you see and make players look like they cannot hit the net.

### B. Passing

**B1. Passes have no risk.** *Confirmed. High.*

> **Done.** About 76% completed and 9% picked off.

- Interceptions are only checked every 0.25 s. A pass moves about 16 ft in that time, but a defender must be within 2.6 ft of a sampled point. The puck jumps over sticks.
- On top of that, a defender who does reach it only gets a 35% roll, often reduced to 0 by `_steal_p`.

**B2. Passes blink instead of travelling.** *Confirmed. High.*

> **Done.** Frames every 0.1 s, physics every 0.05 s.

- Frames are 0.5 s apart. A typical 31 ft pass takes 0.47 s. The browser is guessing the whole pass from its two ends. At 4x it is worse.

**B3. Ping-pong passing.** *Confirmed. Medium.*

> **Done.** Passing straight back is marked down, except on a give-and-go.

- `[5.0s to 5.5s]` Robertson to Rantanen and straight back across the zone. No drawing a defender in, no reason for either pass.
- Cause: `_pass_candidates` scores how open a teammate is right now. It does not remember who just passed, or ask what the pass creates.

**B4. Passes go to where a player is, not to a play.** *Confirmed. High.*

> **Done.** Passes lead the receiver.

- The target is the receiver's position plus a short lead. No pass goes to open ice, behind the defence, off the end wall or to the back post. Receivers do not give a target or change their route to get open.

**B5. Every passer is nearly the same.** *Confirmed. Medium.*

> **Done.** Accuracy, speed, vision and risk depend on the passer.

- Speed is fixed at 66 ft/s and there is no aiming error. Hands only nudge which option is picked. Pressure, backhand, distance and fatigue change nothing.

**B6. Dumps and clears are straight lines.** *Confirmed. High.*

> **Done.** Rims follow the boards. The net is solid.

- `[33.5s to 33.8s]` Harley clears from behind the net and the puck goes **through the net** and across the slot.
- Cause: `_do_dump` draws a straight line to its target. The net is not solid. The "rim" label is only text; the puck does not follow the boards.

**B7. Pointless icing.** *Confirmed. Medium.*

> **Done.** Dumps wait for the red line unless a team is trapped, tired or short-handed.

- `[41.0s to 42.5s]` Joki carries through the middle with room and teammates, then fires it down for icing.
- Cause: the neutral-zone dump in `_decide` is a random roll that does not check the red line. 61 of 132 such dumps (46%) came from before the red line.

### C. Shooting and goalies

**C1. No shot is created by a move.** *Confirmed. High.* The shot type is picked after the release (`_choose_shot`). The one-timer, tip or deke is a label. Nobody sets a screen, opens up for a one-timer or pulls the puck around a defender to make it.

> **Done.** Fakes, dekes, one-timers and tips happen before the release and change it.

**C2. Shot danger does not match the picture.** *Confirmed. High.* Rush, net-front, one-timer and slot chances are squeezed into 6 regions (`_CHANCE_MAP`, `REGION`). A "one-timer" from the engine becomes a generic slot shot.

> **Done.** Each engine chance has its own area and its own set-up plays.

**C3. Goalies are markers on a string.** *Confirmed. High.*

> **Done.** Goalies have states, travel time and size.

- `_goalies` slides them toward a point 4 ft out from the net, in line with the puck. No ratings, no set position, no post play, no butterfly, no recovery after a save.
- They never play the puck, so every dump-in is a free retrieval.

**C4. Rebounds are random.** *Confirmed. Medium.* `_aftermath` drops the puck at a random spot in the slot, whatever the shot, save or goalie.

> **Done.** The puck leaves the pad or stick in a direction that fits the shot.

**C5. Blocks are scripted.** *Confirmed. Medium.* The blocker is sent to the lane only because the engine says he blocks it. Other defenders do not try.

> **Done.** Defenders step into lanes on their own.

### D. Defending

**D1. Nobody steps up on the puck carrier.** *Confirmed. Critical.*

> **Done.** One man always takes the carrier.

- `[3.0s to 5.0s]` Robertson skates from one blue line to the other with Stützle and Spence behind him and no one in front.
- `[22.0s to 23.5s]` Halliday does the same the other way.
- Cause: in the neutral zone, both defencemen are assigned to the two most advanced attackers **without** the puck. One forward is told to handle the carrier, usually from behind.

**D2. Pressure without a result.** *Confirmed. High.* Checkers arrive and skate alongside. Winning the puck is one small roll. There is no steering to the wall, stick lift, body position, board battle or second man.

> **Done.** Poke checks, stick lifts, board battles and a second man.

**D3. Hits barely exist.** *Confirmed. High.* A hit only happens in `_gain`, after a dump, if a chaser is within 6 ft, 30% of the time. It has no effect: the player hit keeps the puck and his speed.

> **Done.** About 30 to 58 hits a game, and the man who is hit loses speed and often the puck.

**D4. Defenders swap jobs constantly.** *Confirmed. Medium.* `_assign` gives jobs to the nearest player again each step. There is no "this is my man until I hand him over", which causes both double coverage and free men.

> **Done.** A man keeps his job until the play changes.

**D5. Breakaway positioning looks backwards.** *Likely. High.*

> **Done.** Checked and corrected.

- `[56.0s to 57.5s]` Nelson's rush has Spence in front of him while everyone else bunches in the centre circle behind.
- Cause: in the `rush` branch of `_spots`, the comment says defenders "trail the breakaway", but `min(u, pu - 9)` places them between the puck and their own net. The same line pulls everyone 40% toward the middle.

### E. Structure and spacing

**E1. Clumping.** *Confirmed. Critical.*

> **Done.** Teammates keep their spacing. Bodies cannot overlap.

- `[9.5s to 10.5s]`, `[48.0s]`, `[56.5s]` and `[62.5s]`: 6 to 8 skaters in one small area with the rest of the ice empty.
- Cause: all spots are measured from the puck, distant spots are pulled toward it, and two players per team can be forced onto it as well.

**E2. No breakout.** *Confirmed. High.* The positions exist, but there is no order of play. The first defenceman does not check his shoulder, his partner does not call an option, and the wingers do not time their arrival.

> **Done.** Six breakouts: up, over, wheel, reverse, stretch and middle.

**E3. No real rush.** *Confirmed. High.* Support skates level with or behind the puck. No middle drive, no wide lane to back a defender off, no timed trailer.

> **Done.** Wide lane, middle drive and trailer.

**E4. The cycle is one man on a track.** *Confirmed. High.* `_OZ_PATTERNS` is four fixed routes for the carrier. Teammates do not react to them.

> **Done.** Seven attacking-zone plays, each with moving parts.

**E5. Off-puck runs are on a timer.** *Confirmed. Medium.* Forwards cut to the net when `(gc + hash) % period < 2.4`. They go because the clock says so, not because a lane is open.

> **Done.** Runs start from the play and the space, not from a timer.

**E6. Players float.** *Confirmed. Medium.* Anyone near his spot is moved in a small loop so he never stands still. Real players stop, pivot, face the puck and go.

> **Done.** Players stride, glide, stop, turn and skate backwards.

**E7. Reactions are late and identical.** *Confirmed. Medium.* `_hold_targets` keeps an old destination for up to 1.2 s, or longer if it moved less than 6 ft. It is the same for a star and a fourth-liner.

> **Done.** Reaction time depends on hockey sense.

**E8. Most tactics barely show.** *Confirmed. High.* `forecheck`, `defense` and `pp_style` change some standing spots, but no decision, pass, shot or steal in `live_play.py` reads any tactic. **`shot_selection` and `pk_style` change nothing you can see**, though they do affect the engine.

> **Done.** Forecheck, defence, shot selection, power play and penalty kill settings all change what you see.

### F. Loose pucks

**F1. Nobody goes to get it.** *Confirmed. High.*

> **Done.** The two nearest men race for it, with a support man behind.

- `[18.5s to 20.5s]` The puck slides into Ottawa's corner with all ten skaters a zone behind. The goalie stays home.
- Cause: on a moving puck, chasers aim at where it is now, or at a fixed target point, not where they can actually meet it.

**F2. Fast pucks cannot be touched.** *Confirmed. Medium.* Any loose puck over 45 ft/s is ignored by everybody. Nobody can knock down a clear or stop a rim at the point.

> **Done.** Fast pucks can be knocked down, with lower odds.

**F3. No board battles.** *Confirmed. High.* The first player within 2.6 ft gets clean possession.

> **Done.** About 44 to 51 battles a game.

### G. Faceoffs

**G1. The puck drops before players are ready.** *Confirmed. High.*

> **Done.** The puck drops when both sides are set.

- `[46.5s to 47.3s]` Dallas's centre, Nelson, is still skating in from the blue line. Greig wins the draw against nobody.
- Cause: the wait is a fixed random time (8 to 10.5 s after icing), not a check that everyone is set.

**G2. The draw is won to nobody.** *Confirmed. High.*

> **Done.** The draw goes toward teammates, and they are first on it.

- The puck always goes 18 ft back. In the attacking zone the point men stand about 40 ft back. Median gap between puck and defenceman at the drop is 23 ft, and possession is then simply handed to him.

**G3. No plays off the draw.** *Confirmed. Medium.* No tie-ups, no wingers jumping, no set plays. Everyone collapses into the circle.

> **Done.** Back to the point with traffic, a winger jumping in, a tie-up, or into the corner from your own end.

**G4. The highlight is on the wrong dot.** *Confirmed. Easy fix.*

> **Done.** The right dot lights up.

- `[37.5s]`, `[47.0s]` and `[62.0s]`: the yellow glow shows the **previous** faceoff's dot.
- It goes wrong often: the dot changed from one draw to the next in 174 of 241 draws (72%).
- Cause: `SimTracker.js:4061` uses `P.foDot` during set-up, but line 3594 only updates it once the draw is won.

### H. Line changes

**H1. Whole lines leave during their own attack.** *Confirmed. Critical.*

> **Done.** Changes wait for a safe moment.

- `[33.0s to 34.0s]` Eklund, Halliday and Pinto leave right after a shot with the puck still behind Dallas's net. Zub and Chabot are left alone.
- `[53.0s to 54.5s]` Greig, Zetterlund and Klapka do the same.
- Cause: `live_motion.py:2062` counts any loose puck deep in the attacking zone as a "good" time to change.

**H2. Players leave while defending.** *Confirmed. High.* `[33.0s to 33.8s]` Dvorsky heads off while Dallas is still trapped. Once the change deadline passes, the player goes regardless of danger.

> **Done.** Nobody leaves while trapped unless the wait gets too long.

**H3. Units swap all at once.** *Confirmed. Medium.* Real changes go one at a time, with the far-side player often staying on.

> **Done.** At most two men are between the ice and the bench. Shifts were also rebuilt, see section 12.

### I. Movement and feel

**I1. The simulation is too coarse.** *Confirmed. High.* Physics runs at 4 Hz and frames are sent at 2 Hz. This causes B1, B2 and B6 and hides every quick move.

> **Done.** 20 physics steps and 10 frames a second.

**I2. Players have no direction.** *Confirmed. High.* There is no facing, so no backward skating, pivots, forehand or backhand, or shoulder checks. A defenceman backing up looks the same as one chasing.

> **Done.** Every player has a facing.

**I3. The puck slides across the ice during whistles.** *Confirmed. Medium.* `[43.0s to 46.0s]` After icing, the puck glides about 140 ft on its own to the next dot. Hide it, or have a linesman carry it.

> **Done.** The puck is hidden between the whistle and the next draw.

### J. Screen, captions and stats

**J1. Shots on goal update late.** *Confirmed. High.*

> **Done.** A shot counts when it is shot.

- `[0s to 1.9s]` "1 save tonight" shows with SOG still 0. `[33.0s]` SOG jumps from 1 to 3. `[58.0s]` Kochetkov covers a Dallas shot, yet Dallas still shows 0 when the clip ends.
- Cause: SOG comes from server snapshots placed at the **end** of the buffered chunk (`queueSnapshot(lite, P.bufferedTo)`), not at the shot. The delay grows with speed.

**J2. The booth describes a different game.** *Confirmed. High.*

> **Done.** Calls are built from what was shown. See N1.

- `[52.5s]` "Ottawa coming the other way", after Ottawa has been attacking for about 14 s. `[57.5s]` The same line while Dallas is on a rush.
- `[16.0s]` "Spence with speed" while he is standing still.
- `[18.0s and 23.5s]` "Snapshot, Oettinger holds on", with no such save on screen.
- Causes: the "Okay, {team} coming the other way" bridge in `booth_stories.py` is not tied to possession, and `bu_wide` only checks position, never speed. The third is *likely* late lines left in the voice queue after sound was turned on.

**J3. Left and right are swapped.** *Confirmed. Easy fix.* `_lane` treats positive y as left, but the screen draws positive y downward. Spence is on his left side and is called on the right. Winger sides in `_faceoff_spots` use the same convention, so check them together.

> **Done.** Left and right match the screen.

**J4. Markers are hard to read.** *Confirmed. Medium.* Players are tiny (`SK_R = 0.85`). Dallas is a white square with a thin green line on white ice. Numbers are missing on the ice and show as "?" in the on-ice strip. Name tags are bigger than the players and cover the puck in traffic.

> **Done.** Drawn players, numbered tags and solid colours.

### K. Coaching orders

**K1. Four orders share one broken line number.** *Confirmed. Critical. Small fix.*

> **Done.** All seven line and pair orders put the right unit on the ice, covered by a test.

- The engine now rolls its lines on a clock and keeps the current line in `_rot` (`_gm_rotation_unit`, `engine.py`). The live coach still reads the old value, `_shift`, in `_deploy` (`player_tracking_sim.py:1306`).
- That old value said "first line" in about 99% of 8,983 checks. It matched the line really on the ice about **31%** of the time.

| Order | Result | Why |
|---|---|---|
| Shorten bench | Line shares identical to normal rotation in 3 of 3 games tested | It only acts when the fourth line is up, and the stale value almost never says so |
| Next line: F1 | Right line 9% of the time (240 shifts) | The code thinks line 1 is already out, so it does nothing |
| Next pair: D1 | Right pair 27% of the time | Same |
| Timeout | Top unit out 5% of the time | Same |
| Next line: F2, F3, F4 | Right line 100% of the time, but first pair forced out 100% | The pair is filled in from the stale value |
| Next pair: D2, D3 | Right pair 100% of the time, but first line forced out 100% | Same |
| Double shift | *Likely* broken the same way | It only acts when the third or fourth line is up |
| Roll lines, bench a player | **Work** | They do not depend on the stale value |

- Fix: read the current line and pair from the same place the engine sets them. If only a line is ordered, leave the pair alone, and the reverse.

**K2. "Next line" can take minutes.** *Confirmed. High.*

> **Done.** The ordered unit goes on at the next safe change.

- The order counts shot attempts, not shifts. In 16 orders, the wait until two of that line were on the ice ran from **2 to 147 game seconds**.
- The screen says "next whistle or line change". The server says "the next unplayed shot attempt". Neither tells you when.

**K3. Tactics are almost too weak to matter, and one is backwards.** *Confirmed. High.*

> **Done.** Decision 6: about 5 to 8%, always with a cost.

Same 68 seeded games replayed with each setting (4 matchups):

| Setting | Effect on expected goals |
|---|---|
| Shooting: Patient | Yours **+1.1%** |
| Shooting: Fire away | Yours **-0.7%**, with the same number of attempts (71.4 against 71.3) |
| D posture: Collapse | Theirs -1.0% |
| D posture: Pinch | Theirs +1.0%, and no gain for you |
| Forecheck: Hard | Yours +1.1%, theirs +1.1% |
| Forecheck: Sit back | Yours -1.6%, theirs about the same |
| Power play and penalty kill styles | No clear change (0.5% or less) |

- These are small shifts, so treat the direction as more reliable than the size. Goals were too noisy to separate.
- In the engine formula, Patient beats Fire away on every number and Collapse has no cost. There is no real choice to make.
- The button text promises "takes more, lower-quality shots". It does not take more. The coaching card can still recommend it.

**K4. The CPU coach only wakes up if you give an order.** *Confirmed. High.*

> **Done.** The other coach works whether or not you give an order.

- Its goalie-pull logic runs only when at least one coaching effect exists. In the same 68 games it pulled its goalie **0 times** with no order given and in **23 games** after one harmless order.
- CPU timeouts are only a message. Nothing changes.

**K5. Any order rewrites the rest of the game.** *Confirmed. Medium.* Even a small one re-simulates everything unplayed, so the final score can change for reasons unrelated to the order. The change itself is smooth: 29 mid-play orders showed no clear jump on screen.

> **Left as is.** By design: an order has to change what comes after it. The screen now says so.

**K6. There is no way back.** *Confirmed. High.* The screen never sends "off" for Shorten bench or Roll lines, although the server supports it. Nothing clearly shows which one is active.

> **Done.** Normal rotation switches both off, and active orders are shown.

**K7. Advice gets lost.** *Confirmed. Medium.*

> **Done.** Advice goes to the bench card and the bell. It expires in game time.

- `AlertEngine` messages (cold player, hot player, shuffle a struggling line) are never displayed, because they only show when the notification feed does not exist, and it always does.
- Advice cards close after 9 real seconds at any speed, and are recorded as if you dismissed them.

**K8. Tired players are only tired on paper.** *Confirmed. High.* The panel warns that tired skaters lose races. Nobody on the ice slows down (R11). The panel's shift clock and the engine's fatigue also come from two different counters.

> **Done.** Tired players skate slower and react later.

### L. Special teams and the empty net

**L1. A power play looks like five-on-five.** *Confirmed. High.*

> **Done.** 1-3-1, umbrella, overload, 5-on-3 and 4-on-3 shapes. Each spot goes to the man who suits it.

- With the puck in the attacking zone, power-play skaters stand about as far apart (19 ft to the nearest teammate, 20 ft at even strength) and only slightly wider.
- Someone is near the net in only 16 to 30% of that time, no better than at even strength.
- Over about 2.7 hours of power-play time, the puck was in the attacking zone 56% of the time and in the power play's **own end 28%**.

**L2. Empty nets make saves.** *Confirmed. Critical.*

> **Done.** Decision 5: nobody in the net means a shot on target goes in.

- 313 attempts at the user's empty net gave 44 goals. On target it was 156 shots: **112 kept out, 44 in**.
- Cause: `resolve_goal_probability` limits the goalie factor and caps any shot at 72%, so having no goalie is treated like having a weak one. The caption then says "kept out", with nobody there.
- This is engine code, so fixing it changes results in every simulated game. See decision 5.

**L3. You cannot pull the goalie on a power play or at 4-on-4.** *Confirmed. Medium.* The button requires even strength. The server allows it.

> **Done.** You can pull the goalie any time you are not short-handed.

**L4. The scoreboard never says whose net is empty.** *Confirmed. Medium.* It shows "Extra attacker" with no team.

> **Done.** The scoreboard names the team.

**L5. Penalties have no reason.** *Confirmed. Medium.* Every call is "2-minute minor", never tripping or hooking. Nothing on screen causes it either.

> **Done.** Penalties have a reason, for example "Tripping".

**Checked and fine:** all 23 penalised players tested sat in the box for their penalty and none appeared on the ice.

### M. Overtime and the shootout

**M1. Overtime power plays are shown as 3-on-3.** *Confirmed. High.* In 2 of 6 overtime games the engine had penalty shots, but the picture and label stayed 3v3. It should be 4-on-3.

> **Done.** A penalty in overtime is played and labelled 4-on-3. The label was not seen on screen during the checks.

**M2. Overtime runs on a metronome.** *Confirmed. High.* Even-strength attempts came **exactly 18.0 s** apart in every overtime measured, and 7.0 s apart during penalties. It is the same problem as R2 and easier to notice.

> **Done.** Overtime shots are no longer evenly spaced.

**M3. Every shootout attempt is the same.** *Confirmed. High.*

> **Done.** Each shooter has his own way in. The best shooters go first, only dressed players take part, a coin toss decides who starts, and you can pick your order.

- The shooter glides straight down the middle at about 13 ft/s, a gentle coast, for 5.5 s. Then he shoots. No deke, no change of speed, no reaction from the goalie.
- The home team always shoots first.
- You cannot choose shooters. They come from the full team list, not the dressed lineup, so a scratched player could appear (*likely*, not seen).

**M4. Shootout goals are silent.** *Confirmed. Medium.* The screen has no handling for `shootout_attempt`, so there is no shot or save sound, no flash and no goal celebration.

> **Done.** Shootout attempts have calls, results by round and reactions.

### N. Booth and sound

**N1. The server places calls well. The screen plays them late.** *Confirmed. High. This is the main cause behind J2.*

> **Done.** Lateness is measured in game time and each line is checked before it is spoken.

- On the server, only 3% of play-by-play lines name a skater who is off the ice, and most have no delay.
- The screen then queues them for the voice and lets each wait up to **6 real seconds**. At 4x that is about 14 seconds of play.

| Line spoken this much late | Named player gone, or play stopped | Puck more than 40 ft away |
|---|---|---|
| 6 s of play | 19% | 60% |
| 14 s of play | **41%** | **73%** |

- In the clip: `[62.5s]` "Nelson moves it to Englund" about 3 s after both went to the bench. `[26.3s]` "feeds Pinto" when Pinto already had it. `[28.7s]` a save call about 1.7 s after the shot.
- Fix: measure lateness in game time, check the line is still true before speaking, and shorten or skip lines at 4x and 8x.

**N2. The booth credits draws to players who are not there.** *Confirmed. High.* At the drop, the named winner was not on the ice in **24 of 169** draws (14%). In 17% he was not his team's closest skater to the dot. `[40.0s]` shows "OTT win the draw" while Dallas has the puck.

> **Done.** The winner is the man who took the draw, and his team gets the puck first about 96% of the time.

**N3. Goal calls and replays can disagree.** *Confirmed in code. Medium.* The goal call uses the engine's assists, the replay uses the last pass on screen (R4). Two different passers can be praised for one goal.

> **Done.** Both use the real assists.

**N4. Milestone calls never play.** *Confirmed in code. Medium.* They were written inside `_derived_event`, which never receives goals.

> **Done.** Milestone calls play after the goal.

**N5. Stories have no ending.** *Likely. Low.* `[31.7s]` "Keep an eye on one player tonight" has no follow-up until a later whistle.

> **Done.** A story that is cut off is picked up again at the next quiet spell.

### O. Stats and momentum

**O1. "Sim to end" breaks ice time and faceoffs.** *Confirmed. High.* Leaving at about 43 minutes gave **426 and 428** total skater minutes. A full game gives about 600. The faceoff count froze at that moment too.

> **Done.** Ice time and faceoffs are filled in to the final horn.

**O2. Momentum ignores most of the game.** *Confirmed. Medium.* It moves on shots and penalties only. A long shift trapped in your own zone changes nothing.

> **Done.** Zone time, hits and trick plays move it too.

**O3. Hits, giveaways and takeaways are not tracked.** *Confirmed. Medium.* The view draws a hit while the stats panel says hits are not tracked.

> **Done.** Counted for the live panel only, never for season stats (decision 2).

**O4. PDO is mislabelled.** *Confirmed. Easy fix.* The value is about 100 while its note says 1.000 is average.

> **Done.** The note says 100 is average.

### P. Rules and flow

**P1. "Out of play" while the puck is on the ice.** *Confirmed. High.* `[5.7s]` and `[34.3s]`. It never leaves the rink. This is A5 seen from the rules side.

> **Done.** See A5.

**P2. Icing is called when the defending team loses the race.** *Confirmed in the clip. Medium.* `[42.7s]` Nelson of Dallas reaches the dots ahead of Chabot, so a hybrid icing would be waved off.

> **Done.** Hybrid icing: waved off when the side that iced it gets there first.

**P3. Crowds at the bench.** *Confirmed. Medium.* `[6.3s]`, `[35.0s]` and `[59.0s]` show old and new units together, with ten or more skaters of one team piled at the boards. Counting only players who have fully joined, a side is still short about 7% of the time (H1 to H3).

> **Done.** Short a skater about 1% of the time, down from 7%.

**P4. Game rhythm.** *Measured.* About 60 faceoffs a game, 26 of them goalie freezes, 10 icings, 8 to 9 pucks out of play, 0 offsides and 1 to 2 hits. The total is believable. The mix is not.

> **Done.** About 62 to 70 faceoffs, 6 to 10 offsides and 9 to 12 icings a game. Offsides are a little above the target of 2 to 6.

### Q. Screen, controls and speed

**Q1. No player has a number.** *Confirmed. High.* 168 of 168 player records in the test had none, and your clip shows "?" for everyone. The live view looks for `jersey_number`, and nothing assigns one to normal players. Help says markers show numbers.

> **Done.** Every player has a number. Retired numbers are respected.

**Q2. Replays never play at your speed.** *Confirmed. High.* They only run at 2x or slower. At 4x you never see a goal again.

> **Done.** Replays run at every speed.

**Q3. Help describes the rink upside down.** *Confirmed. Easy fix.* It puts the benches at the top and penalty boxes at the bottom. The drawing has the opposite.

> **Done.** Help matches the drawing.

**Q4. "Leave game" is not clear about what it does.** *Confirmed. High.* The text says the rest will be fast-simmed. In fact the live game is thrown away and the whole game is simulated again later. The score you were watching is lost.

> **Done.** The text says the result will be thrown away and how to keep it.

**Q5. Things cover each other.** *Confirmed. Medium.* The chat icon sits on Pull Goalie, captions cover bench labels, old shot circles look like loose pucks, and "player meeting" alerts scroll during play.

> **Done.** Things have their own place. The helper icon has its own corner.

**Q6. The same seed did not always give the same game.** *Confirmed. Cause not traced.*

> **Partly done.** The live game repeats exactly for the same league. A freshly created league and the same league after loading do not give the same game, which is outside the live view and was not changed. The report always uses the loaded copy.

- Inside one server run it repeats exactly. Five separate runs with the same seed and the same player names gave 2-5, 2-1, 3-2, 2-3 and 3-2.
- The difference may come from league creation, not the live game. It matters for testing: compare results inside one run, or from one saved franchise.

**Q7. Speed is fine.** *Measured. Good news.*

> **Done.** Still fast enough: about a minute of computing for a full game.

| Work | Time or size |
|---|---|
| Build 16 s of play | Usually 55 to 85 ms, first one up to about 1.3 s |
| Build 64 s of play (the 8x chunk) | About 0.25 s, for roughly 13 s of viewing |
| Re-simulate after an order | About 0.1 s |
| Play data for 16 s | About 21 KB |
| Status data sent with it | About **85 KB every time** |

- There is plenty of room for the finer physics in 4.4. Send only what changed in the status data, and that pays for the extra frames.

### S. Reads, reactions and personality

Here "open" means no opponent within 12 ft, "near" means 6 to 12 ft, and "tight" means under 6 ft.

**S1. More than a quarter of passes are line changes in disguise.** *Confirmed. Critical. Quick fix.*

> **Done.** A man who is due to change gets it deep or keeps going. The timer no longer forces a pass.

- When the carrier's line is due off, `_change_timing` (`live_motion.py:1985`) marks him, and `_decide` makes him pass at once to his best-scored teammate.
- That is **1,306 of 4,663 passes (28%)**, about 218 a game. Every pass released the instant it arrived came from this.
- **21% of all passes go straight back** to the player who just passed. Half of those are forced this way, because the receiver is often on the same tired line and gives it back.
- This is a large part of the ping-pong in B3. It has nothing to do with the play in front of them.

**S2. Pressure hardly changes what a player does.** *Confirmed. Critical.*

> **Done.** Pressure changes accuracy, choice and speed of decision.

What the carrier does at each decision in the attacking zone:

| | Keeps it | Passes | Shoots |
|---|---|---|---|
| Open | 72% | 19% | 8% |
| Near | 77% | 17% | 5% |
| Tight | **84%** | 16% | 0% |

- A checker arriving should make him move it, protect it or beat the man. Here he is *more* likely to just keep skating his route.
- Cause: `_carrier_target_raw` picks where to skate without looking at any defender. The only response to a body is `_separate`, which pushes two overlapping players apart.

**S3. Wide open in the slot, they hesitate or leave.** *Confirmed. Critical.*

> **Done.** Open in the slot he shoots, attacks or moves it.

- Open there, they shoot on 31% of decisions, pass on 7% and keep it on 62%.
- While open with the puck in the slot, they are moving **away from the net 40%** of the time.
- For players who were not the engine's next shooter, 360 open slot touches ended in a shot or pass: 214 shots and 146 passes. **Every one of those shots is built to miss or be blocked.** So being open never pays off.
- Cause: a failed dice roll in `_open_look` means "hold it and walk in", but the code then sends him back to one of four preset routes, which usually leads out of the slot.

**S4. Open teammates are not seen.** *Confirmed. Critical.*

> **Done.** Every teammate is weighed. Vision decides who is noticed.

- About 156 times a game, the carrier had a teammate open in the slot with a clear lane, who was not the scheduled shooter. He got the puck **19%** of the time.
- Nobody calls for it, taps his stick or opens up, and the carrier has no idea the chance is about to close.

**S5. Every pass decision is the same formula.** *Confirmed. High.*

> **Done.** Choices are weighted, and smart players pick the best one more often.

- `_pass_candidates` scores each teammate and the top score wins. The puck went to the top choice in 9,320 of 9,363 passes (**99.5%**).
- No player prefers a safe pass, a risky one, his favourite winger or his own shot. No one misreads a play. The same picture always gives the same pass.

**S6. Players do not react to each other.** *Confirmed. High.*

> **Done.** Defenders bite on fakes, teammates open up and support.

- When a pass leaves the stick, 87% of defenders change course in the next moment. At **any** moment, 82% do. So the pass itself causes almost no visible reaction.
- The code tells all ten skaters the pass's destination the instant it leaves (`_anticipate`). Nobody reads it early, nobody bites, nobody is late. They all just drift to new spots.
- After a turnover, the typical player needs 1.25 s to start back. Smart players are quicker (1.17 s against 1.53 s), but the same gap appears for fast players. Defensive rating makes almost no difference (1.33 against 1.39).
- These reactions are missing completely: biting on a fake, a goalie going down early, a defender turning the wrong way, two players switching, a trailer yelling for a drop, covering for a pinching defenceman.

**S7. Ratings do not create personality.** *Confirmed. Critical. This is why they all play the same.*

> **Done.** Playing styles with their own habits: sniper, playmaker, dangler, power forward, two-way, and three kinds of defenceman.

Top and bottom quarter of 287 forward games, by hands:

| | Weakest hands | Best hands |
|---|---|---|
| Time holding the puck | 1.8 s | 1.8 s |
| Touches that end in a pass | 74% | 73% |
| Touches that end in an unscheduled shot | 8% | 12% |
| Gets past a defender in front of him | 23% | 25% |

- Sorting by offensive sense, speed or strength gives nearly the same table. Better players mostly just touch the puck more.
- Cause: about 40 detailed ratings are averaged into six numbers, and one of those is thrown away (R11). Passing accuracy, vision, creativity, one-timer, shot power and shot selection have **no separate effect** on play.
- The game already works out player tendencies: scorer, playmaker, shutdown defender, puck-moving defender, power forward (`detect_emergent_tendencies`). **The live view never reads them.**

**S8. A deke does nothing.** *Confirmed. High.*

> **Done.** A deke beats a man or loses the puck.

- The puck wiggles side to side by up to 1.5 ft on a fixed rhythm. It wiggles the same with nobody near, and no defender ever responds.
- Getting past a defender is just two skating paths crossing. That is why hands do not matter.

**S9. No quick plays.** *Confirmed. High.*

> **Done.** One-touch plays and one-timers.

- After receiving a pass a player must wait 0.6 to 1.2 s before he may decide anything. So one-touch passes, tip plays and real one-timers cannot happen by choice.
- Only 25 of 1,456 shots (**1.7%**) left within half a second of the pass.
- The engine asked for a one-timer 142 times. The shot came quickly in **6**. The typical "one-timer" was held for over 3 seconds.

**S10. Attacks repeat.** *Confirmed. High.*

> **Done.** Seven attacking plays, six breakouts, and recent plays are less likely to be repeated.

- Before a shot, **28%** have no pass at all in the previous 6 s and **18%** have only a zone-entry pass. A single cross-ice pass is 2.5%.
- **71%** of final passes inside the zone come from near the side walls, because the code parks the feeder there on purpose.
- Only 1% of passes come from behind the net: about 8 a game, and a shot rarely follows.

**S11. There are no trick plays.** *Confirmed. High.*

> **Done.** Fourteen trick plays, about 6 special ones a game. See 4.15.

- Not in the live code at all: between the legs, spin move, toe drag, no-look pass, fake shot, lacrosse goal, bank off the net, slip pass through a defender, planned give-and-go. Drop passes happen only when the teammate behind happens to score highest.
- Saucer passes are a 20% dice roll on long passes, not a way over a stick.
- Shot types in 723 shots: wrist 40%, snap 34%, slap 17%, backhand 5%, one-timer 3%, deke 6 shots, wraparound 1, tip 0. All are chosen **after** the release (C1). The shooter typically moves only 3.7 ft sideways in the last second, so you could not see a move anyway.

**S12. The talent is real, but it is lost on the way to the ice.** *Confirmed. Critical.*

> **Done.** Ratings are compared with the whole league, by exact name.

Your players are different on the roster. Among 640 skaters in one league, single ratings run from about 60 to 97. Some forwards are 14 points better at shooting than passing, and others are the reverse. Then this happens:

| Step | What goes wrong |
|---|---|
| 1. 111 ratings become 6 numbers | Shooting, passing vision, faceoffs, discipline and confidence are all averaged into one "offensive sense" number. **A sniper and a playmaker come out the same** |
| 2. Some ratings land in the wrong number | They are matched by pieces of words. "Hands" includes **media handling** and goalie stick handling. "Speed" includes passing speed. "Defence" includes tipping shots |
| 3. Some are missed completely | **Deking**, passing accuracy, explosiveness, stamina and tight-space control are used nowhere on the ice |
| 4. Players are ranked against tonight's lineup | 70% of each number is the player's rank in this one game. The best skater in a weak game looks as good as the best in the world |
| 5. Defence is thrown away, physical play is unused | See R11 |
| 6. A shared speed limit | About **half** of all skaters reach the same top speed |
| 7. The decision code barely looks | See S7. Hands and sense only nudge a few dice rolls |

"Star" status has the same problem: **32% of forwards** count as stars, so it means very little.

**The test that proves it.** I gave one team the best possible on-ice numbers and the other the worst possible, then swapped them. 8 games:

| | Perfect team | Worst team |
|---|---|---|
| Average skating speed | 8.4 mph | 6.6 mph |
| Share of puck time | 63% | 37% |
| Time holding the puck, per touch | 1.6 s | 1.7 s |
| Touches that end in a pass | 66% | 61% |
| Times they won the puck from the other team | 972 | 971 |
| Passes intercepted | 14 | 16 |

Talent makes a player quicker and gets him the puck more. It does **not** change *what he does with it*, and the best team possible is no better at taking the puck away than the worst. Real players sit far closer together than this, so in a normal game you see almost nothing.

**S13. Half the league is the same player on paper.** *Confirmed. High.*

> **Done.** Decision 11: the minimum is 64. Players at 74 or 75 fell from about 47% to 7%. New leagues only; saved ones keep their ratings.

- In four new leagues, **46 to 48% of NHL skaters are rated 74 or 75 overall**. About 6% are 88 or higher. Nobody is below 74.
- **Cause: a minimum rating.** `enforce_minimum_player_ovr` (`player.py:1152`) lifts every weaker NHL player up to 74. I watched one league being created: **272 of 640 skaters were lifted**. Before that they ranged from **55 to 74**, with a typical player at 69.
- So the game does create real fourth-liners, then makes them all the same.
- Their single ratings still differ, but third and fourth lines look the same on every team, and overall drives much of the engine.
- The AHL had the same problem, and a code comment shows it was fixed there by lowering the minimum. Do the same here: a minimum near 62 to 65 would catch only broken players.
- This affects contracts, trades and results, so treat it as a separate change with its own balance check.

**What is not broken:** the engine does use talent. It gives better players more shots and assists, and shooting against passing tilts who shoots. So the box score knows who your stars are. The live view does not show it.

### T. Do players do their jobs?

The last check asked a simple question: does each player do what his position should do? 4 games, 4 seeds, every skater, 4 times a second.

**The answer in one line: players are assigned to places, not to jobs.** The rules pick five spots from where the puck is. Whoever is nearest gets each spot. That repeats all game.

| Check | Result | What good hockey looks like |
|---|---|---|
| Skater is within 6 ft of where he was told to go | **26%** of the time | Most of the time in a set zone |
| Skater is more than 15 ft from it | **50%** | Rare, except on a turnover |
| A forward is handed a different job | **22 times a minute** | A few times a shift, by a clear switch |
| A defenceman is handed a different job | **15 times a minute** | Less than that |
| Someone in front of the net while his team carries in the zone | **29%** | Most of the time |
| Someone behind the net to help | **Under 1%** | Common on a cycle |
| A defenceman joins below the point | **12%** | Fine for some players, never for others |
| Zone entry with a teammate skating over 14 mph | **51%** | Nearly every rush |
| Zone entry with two teammates up ice in support | **60%** | Most entries |
| Two checkers on the puck carrier | **14%** | A choice, by system |
| The centre is the lowest forward when defending | **76%** | **Good.** Keep this |
| Distance to the nearest checker | About 7 ft | **Fine**, but he rarely does anything (D and S) |

**T1. Jobs are handed out by distance.** *Confirmed. Critical.*

> **Done.** See D4.

- `_assign` (`live_motion.py:1695`) gives each spot to the nearest free player. It never asks who is good at it.
- On a power play, your best one-timer goes to the one-timer spot only if he happens to be closest. Your net-front giant can end up on the wall.
- Jobs also swap as players drift, so nobody finishes what he started. A player heading to the net becomes the high man halfway there.
- **Fix:** give out jobs by role and skill when possession or zone changes. A player keeps the job until it is done, or until two players clearly switch.

**T2. Players chase a target they never reach.** *Confirmed. Critical.*

> **Done.** Targets move with the opponent and the lane.

- Every spot is measured from the puck. When the puck moves, all five targets move too. Players are always late to somewhere that no longer matters.
- This is the "floating" and "disconnected" feeling in your clip. They are not lost. They are chasing a moving dot.
- **Fix:** tie jobs to real things: *this* opponent, *this* lane, the front of the net, a passing option. Update them when those change, not when the puck wiggles.

**T3. Nobody looks at the score or the clock.** *Confirmed. High.*

> **Done.** See V.

- The code that moves players and makes puck decisions never reads the score. Down a goal with a minute left, they play like it is 0-0 in the first.
- The only changes come from a pulled goalie or a different tactic from the bench.
- **Fix:** trailing late means defencemen pinch, forwards hunt, and more shots go in from anywhere. Leading late means safe exits, a third forward high, and pucks off the glass. Full detail is in section V and 4.18.

**T4. Left and right shots do not matter.** *Confirmed. High.*

> **Done.** Shooting hand picks the one-timer side and the power play spots.

- Every player has a shooting hand on his record. The live game never uses it.
- So there are no off-wing one-timers, no strong-side defence pairs, no backhand trouble on a pass to the wrong side, and no forehand to protect.
- **Fix:** use it for one-timers, pass reception, shot angles and power play sides.

**T5. Defencemen never join.** *Confirmed. High.*

> **Done.** Defencemen join in the activation play and pinch on an aggressive forecheck.

- With the puck in the neutral zone, both defencemen are told to stay 28 to 30 ft behind it, always. In the attacking zone they are told to stand on the blue line, always.
- An elite puck-moving defenceman gets exactly the same instructions as a stay-at-home one.
- **Fix:** one may join as the fourth man when it is safe, by style. A forward covers his spot.

**T6. One man goes for a loose puck. Everyone else watches.** *Confirmed. High.*

> **Done.** A support man goes too.

- Only the nearest player on each team chases, except on dump-ins. The others return to spots around the puck.
- There is no support, no outlet and nobody guarding against losing the race.
- **Fix:** first man wins the body, second man takes the puck, third man covers.

**T7. Both teams run from the same drawing.** *Confirmed. Medium.*

> **Done.** Each coach has a default style.

- Unless you choose a power play style, the default is picked from the word "home" or "away". So **every home team runs one style and every away team runs the other**, in every game.
- **Fix:** use the coach and the players on that unit.

#### What each position should be doing

Use this as the checklist when coding and when watching.

| Position | With the puck | Teammate has it | Other team has it |
|---|---|---|---|
| **Centre** | Drives the middle, or slows up to find a trailer | Low support, always a short option | First back, low in the zone, takes the slot |
| **Winger, puck side** | Beats his man wide, or cuts in | Available on the wall | Takes the point man, blocks the lane |
| **Winger, far side** | Shoots off the pass | Drives the net or the far post | Sinks to the slot, then out to his point |
| **Defenceman, puck side** | Walks the line, shoots through traffic | Holds the line, or slides down | Takes the carrier, steers him outside |
| **Defenceman, far side** | Moves it quickly | Safety valve, sees the whole ice | Front of the net, ties up sticks |
| **Goalie** | Stops rims, sets the puck for his defence | Watches the play | Square, set, follows passes |

### U. Styling: it needs a real pixel cartoon look

The menus around the game already have your bold house style. The ice does not. It looks like a **clean diagram with dots on it**, which is the main reason it feels like a tracker and not a game.

"Cartoonish" here means what you said before: **pixel and bold, not silly characters or brawler art.** These should look like real hockey players drawn in chunky pixels.

**U1. The players are not drawn at all.** *Confirmed. Critical.*

> **Done.** Pixel skaters and goalies with poses, drawn by `pixelRink.js`.

- Home skaters are 1.7 ft circles. Away skaters are rounded squares. No body, stick, helmet, jersey or direction.
- The rink styling has **no pixel art in it**. The only pixel things on that screen are the small font labels.

**U2. Text and players go blurry when they move.** *Confirmed in the clip. Cause likely. High.*

> **Done.** One pixel grid, no blur.

- `[40.0s]` CHABOT, KLAPKA, ZETTERLUND and the puck are smeared. NELSON, standing still, is sharp.
- Likely cause: the whole rink is one drawing tilted in 3D by the browser (`.st-rink.is-3d`, `game.css:85549`), so everything moving on it is redrawn softly.
- This has to go before any pixel art is added, or the sprites will blur too.

**U3. The tilt squashes the players.** *Confirmed. High.*

> **Done.** Players are drawn upright on a tilted rink.

- They are painted flat on the ice, so circles become ovals and squares become slanted diamonds. The name tags tilt as well.
- Players should **stand up** from the ice and face the camera, like in a classic 16-bit sports game.

**U4. White team on white ice.** *Confirmed. High.*

> **Done.** Home in colour, away in white with a readable dark or coloured outline.

- Away players are white on near-white ice. The contrast is about **1.04 to 1**, so all you see is a thin outline.
- Tint the ice a little bluer, give every skater a thick dark outline and use strong jersey colours.

**U5. The live screen does not match your newest screens.** *Confirmed. High.*

> **Done.** House pixel style across the live screen.

| | Newest screens | Live game |
|---|---|---|
| Dark outline colour | `#15112b` | `#071233` |
| Corners | Square | Rounded in 118 of 121 places |
| Yellow | `#ffcf1f` | `#ffe23a` |
| Shadows | Hard and offset | Mixed, some soft |
| Pixel art | Portraits and icons | None on the ice |

**U6. Parts of the screen are cut off.** *Confirmed in the clip. Cause not traced. High.*

> **Done.** Checked at 1920, 1600, 1366 and 390 pixels wide.

- On the left, the speed bar, crowd meter and team legend are sliced by the window edge. On the right, the momentum bar's end is cut off.

**U7. Labels bury the play.** *Confirmed. High.*

> **Done.** Name on the puck carrier only. Messages sit above the rink.

- All of these can sit on the ice at once: 12 name tags, banners like OTT WIN THE DRAW, REBOUND, old shot circles and the puck ring.
- `[40.0s]` REBOUND covers Oettinger's name, and the faceoff banner covers two players.
- "ESTIMATED POSITIONS" is always on screen and tells the player the game is fake. Move it to Help.

**U8. Nothing looks like it hits, stops or scores.** *Confirmed. High.*

> **Done.** Snow, hits, sticks, goals and celebrations.

- No snow, stick swing, net bulge, glass shake or celebration pose. A hit is a small ring. A goal looks like a dot entering a box.

**U9. The arena is flat.** *Confirmed. Medium.*

> **Done.** Crowd, glass, boards, benches and ads.

- The crowd is a separate strip of repeated shapes at the top, not around the rink. The benches are empty boxes with a label. The boards are thin lines.

**U10. Styles are hard to change safely.** *Confirmed. Medium.*

> **Done.** Own file, `live-game.css`.

- All styles share one **6.3 MB, 106,000-line** file. The live game has about 620 rules there, and **65 selectors are defined more than once**, with later ones quietly winning.
- The name `.st-rink` is also used by the line builder, so a change to one can break the other.

### V. Score, urgency and momentum

**The answer in one line: the score changes, but nobody on the ice knows it.** This goes deeper than T3. It uses 320 games for shots and 8 full live games for movement.

**V1. Teams do not push when they are losing.** *Confirmed. Critical.*

> **Partly done.** Decision 12: trailing teams push harder. They take about 51.6% of attempts, up from 44% in our games. The target was 55%, and goals stayed at 5.6 a game.

| Even strength | Your live games | NHL |
|---|---|---|
| Shot attempts for a team that is even when tied, once it trails | **About 50.6%** (between 49 and 52) | **About 55%** |

- I compared each team with itself in the same game, so weak teams do not distort it. The change is too small to tell apart from zero, even in the third period.
- **Cause:** the live game picks every shot in `_run_event_driven_game_impl` (`engine.py`). It never uses the score to choose who attacks next, how often, or from where.
- A `score_state` setting for exactly this exists (`engine.py:15010`), but **nothing ever sends it a value**. It is always zero.

**V2. Games you sim have score effects. Games you watch do not.** *Confirmed. High.*

> **Done.** One set of rules for both.

- The quick sim (`engine.py:20009`) raises the losing team's scoring by 12% per goal down and lowers the leader's by 15%, up to two goals.
- The live path has nothing like it. So watching a game and simming it follow different rules, and comebacks are less likely when you are watching.

**V3. They look the same winning or losing.** *Confirmed. Critical.* Last 5 minutes, full strength:

> **Done.** Trailing teams skate harder, send more men in and take more risks.

| | Losing | Winning |
|---|---|---|
| Skating speed | 7.3 mph | 7.4 mph |
| Forecheckers deep in the other end | 2.9 | 3.0 |
| Where the defencemen stand in attack | 27 ft from centre | 29 ft from centre |
| Nearest checker to the puck | 10.8 ft | 9.0 ft |

- A desperate team should be faster, tighter and deeper. The losing team here is **no faster, no deeper and slightly further from the puck**. The small gaps are probably chance.

**V4. Momentum is only a picture.** *Confirmed. Critical.*

> **Done.** Momentum moves confidence, speed and choices, by player.

- The momentum bar, the crowd, a caption and an alert all read it. **No player, no line and no shot does.**
- Hot and cold teams both skate at 7.5 mph and check from the same distance.
- In 320 games, the team with the momentum gets **no more of the next two minutes of shots** than it would anyway.
- After a goal, the scoring team takes 55.5% of attempts in the next three minutes, and 55.9% in the rest of the game. A goal changes nothing.
- So "Ottawa pushing" describes the last shots. It never tells you what is coming.

**V5. A timeout calms a number.** *Confirmed. High.* It halves the bar. Because the bar affects nothing, calming it does nothing. Resting the top line would help, but that often fails too (K1).

> **Done.** A timeout calms the other side's push and rests your top unit.

**V6. The other bench does not fight back.** *Confirmed. High.* The computer coach pulls its goalie only if you have given an order first (K4). It never changes its forecheck or defence because of the score.

> **Done.** The other coach changes tactics with the score and pulls his goalie.

**V7. Nothing big gets a reaction.** *Confirmed. High.*

> **Done.** Benches, crowd and player confidence react to big moments.

- After these, the next shift looks like any other: a goal, a huge save, a fight, a big hit, a penalty kill, a crossbar, or a third goal against in five minutes.
- No bench standing up, no heads down, no crowd-fuelled push, no angry finish to a lost game.

**What does work:** when you trail in the third, the engine gives the top two lines more ice and the fourth line less, up to two goals down. Keep that, and make it visible.

---

## 4. The fix: how it should work

### 4.1 Keep, change, remove

**Keep**

- The engine decides goals, shots, saves, penalties and stats. Nothing here may change a result.
- Seeded randomness, so a game replays the same way inside one server run (see Q6).
- The game clock and presentation clock split.
- The basic flow of penalties, overtime, shootouts and pulled goalies. How they look and score still needs work (L and M).

**Change**

- How play between shots is chosen (4.2).
- How players decide where to go (4.3).
- Puck and skating physics (4.4).

**Remove once replacements work**

- `vs["pre"]` in its current form, the circling "too early" branches, forced puck snaps, script-driven whistles, and most fake shots.

### 4.2 Plan possessions, not just the next shot

Today: *"Shot by Greig in 22 seconds. Fill 22 seconds."*

Instead: *"Greig scores a chance off a cycle. What has to happen first?"* Build it backwards from the shot.

A new planner takes the gap between two engine events and writes a short chain of possessions:

```
Gap: 34 s. Next event: OTT, Greig, slot one-timer, SAVED

1. DAL breakout, wheel play            6 s   ends: controlled exit
2. DAL entry, carried wide             5 s   ends: OTT defender forces a turnover at the line
3. OTT regroup, D to D                 6 s   ends: controlled exit
4. OTT dump-in and forecheck win       8 s   ends: possession on the end wall
5. OTT low cycle to back-side feed     9 s   ends: Greig one-timer, slot
```

Rules:

1. Every possession has a **reason it starts** and a **reason it ends**.
2. The final play is picked to match the engine's chance type, shooter and assists.
3. The shooter plays his normal role until the final play begins.
4. If players disrupt the plan, the planner picks a new chain that fits the time left. It never moves the puck by hand.
5. If a gap is too short for a full play, use quick ones: draw to shot, turnover to shot, scramble.
6. **Group shots into pressure.** When the same team has the next two or three shots, plan them as one long shift in the zone, moving their times closer together. When the other team shoots next, plan a turnover that explains it.
7. **On goals, cast the assists.** The primary assister makes the last pass and the secondary assister the one before. No other teammate touches it after that. With no assist, the scorer wins the puck himself.
8. **Use the tags.** `screened` puts a body in the lane. `gap_held` keeps a defender in front. A blocker starts close enough to block.
9. **Let the defence win.** Turnovers are planned as part of the chain, so the code never has to switch defenders off.

**Let shot times move slightly.** Right now a shot must happen at its exact engine second. Let it land within about 6 s either way, as long as:

- the order of events never changes
- it stays in the same period and the same strength (never across a penalty start or end)
- it never passes another event

This removes much of the need for stalling, snapping and fake whistles. It does **not** fix everything: with shots at least 12 seconds apart, a true rebound needs its shot moved by about 9 seconds or more. Rebound chances therefore need either a larger allowance or a scramble that needs no earlier shot. It does need care wherever event times are stored or compared, so it gets its own step and its own tests.

### 4.3 Give players a brain

Replace "skate to this spot" with three layers.

**Team play**: what the five are doing together (breakout, rush, cycle, forecheck, penalty kill).

**Role**: each player's job within it. He keeps it until the play ends or he hands it over.

**Decision**: what he does right now, checked when something changes and at least every 0.2 to 0.4 s depending on hockey sense.

#### With the puck

Score each option and take one of the best:

| Option | Goes up when | Goes down when |
|---|---|---|
| Shoot | Good angle, open lane, screen, goalie moving | Blocked lane, far out, better pass available |
| Pass | Receiver open **when it arrives**, improves position | Lane covered, just received it from him |
| Carry | Open ice ahead, speed advantage | Defender set in front |
| Protect | Pressure behind, help coming | Help is far away |
| Dump | Past the red line, defence set at the line, tired | Before the red line, numbers advantage |
| Clear | Trapped, tired, short-handed | Open outlet |

A simple way to value it: *chance of success × what it gains − chance of failure × what it costs.* A cross-ice pass at your own blue line costs far more than one in the far corner.

#### Without the puck, attacking

- Find the space where a pass can reach, not just where nobody is.
- Never stand in a line with another teammate and the puck.
- Keep one high player as a safety whenever two are below the goal line.
- Go to the net when the shot is coming, the lane opens or the defender turns his head. Not on a timer.
- Show a clear target: stop, open up, stick ready.

#### Without the puck, defending

- **First man**: approach on an angle, take away the middle, arrive under control.
- **Second man**: take away the most dangerous pass.
- **Third man**: protect the slot.
- **Defencemen on a rush**: stay in front of the puck, about 2 stick lengths away, and force the carrier wide before the blue line.
- Keep your man until you pass him to a teammate.

### 4.4 Physics that support hockey

| Item | Now | Target |
|---|---|---|
| Physics step | 0.25 s | **0.05 s** |
| Frames sent | 0.5 s apart | **0.1 s apart**, in a compact format |
| Pass and shot start, touch, bounce | Guessed between frames | Sent as exact timed events |
| Puck against sticks and bodies | Checked at sample points | Checked along the **whole path** moved |
| Net | Not solid | Solid frame, posts and mesh |
| Rims | Straight line | Follow the boards (`rim_poly` already exists) |
| Pass speed | 66 ft/s always | About 45 to 90 ft/s by distance, skill and pressure |
| Facing | None | Direction, backward skating, pivots |

Smaller steps mean more server work. Measure it first: run physics at 0.05 s but keep decisions at 0.2 to 0.4 s, and send only changes. The target is that 8x speed never stalls.

### 4.5 Contact and battles

Every contest should have a visible result:

- **Poke check**: miss, puck knocked loose, or clean steal.
- **Stick lift**: only from behind or beside.
- **Body check**: carrier loses speed and probably the puck; the hitter is out of the play briefly.
- **Board battle**: 1 to 3 s, extra players arrive, then the puck comes out to a side or gets stuck.
- **Net front**: two players fight for position; the loser has less chance at a tip or rebound.

Use strength, balance, hands, checking, fatigue and who arrived first. Show hits as hits, but keep visual-only hits out of official stats unless you decide otherwise.

### 4.6 Goalies

States: set, moving, post, butterfly, recovering, playing the puck, covering.

- Depth changes: further out on a rush, deeper on a cross-ice threat.
- Moving takes time, so cross-ice passes visibly open the net.
- Save type matches the shot. Rebound direction and distance follow from the save and rebound control.
- He leaves the net for slow dump-ins when he can get there first.

### 4.7 Fake shots

Aim for 10 or fewer per game, down from 97:

1. Do not leave non-shooters alone in the slot. Good defending removes most of these.
2. If a lane is open but no shot is due, show a believable reason: the defender closes, the pass is better, the puck rolls off his stick.
3. Use engine-scheduled misses and blocks for the shots you see. There are already around 60 per game.

### 4.8 Coaching that does what it says

- One source of truth for "who is out now", shared by the engine, the orders and the panel.
- Orders count in **shifts**. "Next line" means the next safe change or whistle, whichever comes first, and the button shows a countdown.
- Every order has three visible states: waiting, active, finished. Lasting orders have an off switch.
- Tactics become real trades. Each gives something and costs something, in the engine and on the ice.
- The CPU coach always runs, uses the same tools, and has a style based on its actual coach.

### 4.9 Special teams, overtime and shootouts

- **Power play:** 1-3-1 or umbrella with fixed jobs (point, two flanks, middle, net front). The net-front job is always filled.
- **Penalty kill:** box or diamond that moves together, with clear triggers for pressure.
- **Empty net:** no goalie means only a miss, a block or a post keeps it out.
- **Overtime:** possession hockey. Regroup, change, attack in twos. Show 4-on-3 when the engine has it, and vary the gaps between shots.
- **Shootout:** 5 or 6 moves chosen from hands, speed and shot, each with a goalie answer. Let the coach pick shooters and order.

### 4.10 A booth that watches the same game

- Each line carries the facts it depends on: who has the puck, who is on the ice, which zone.
- Check those facts at the moment of speaking. If one is false, drop the line.
- At 4x and 8x, use short calls for big moments only.
- Take faceoff winners and passers from what was shown on screen, once R4 makes that match the scoresheet.

### 4.11 Stats that come from one place

- "Sim to end" fills in ice time, shifts and faceoffs for the unplayed part.
- Momentum also reads zone time, looks and hits.
- Every number shown has one source. If a stat is not tracked, do not draw it as if it were.

### 4.12 Screen and controls

- Give every player a number that stays with him, saved with the franchise.
- Keep a short goal replay at every speed, with a setting to turn it off.
- "Leave game" says exactly what will happen, and offers "Sim to end" beside it.
- Nothing covers the puck, the bench or a button.

### 4.13 Read, react, commit

Every player gets the same short loop, run at his own speed:

1. **Notice.** Something changes: a pass, a lost puck, a man left alone, a defender turning his back. He only notices what he could see.
2. **Read.** He judges it. Smart players read it right more often. Others guess, or bite.
3. **Commit.** He picks an action and lives with it briefly. A wrong read costs him a step.

Notice time runs from about 0.15 s for the smartest to 0.6 s for the slowest, and is worse when tired.

| Moment | What you should see |
|---|---|
| A teammate is open in the slot | He opens up and calls for it. The carrier sees it in time or does not, by vision |
| Wide open with the puck | Shoot, or step in and shoot. Leaves only if a better chance exists |
| A checker closes | Move it, shield it, or try to beat him. Never carry on as before |
| A pass is about to happen | A smart defender cheats into the lane. If he is wrong, his man is free |
| Fake shot | Defender drops or goalie sets. Good ones wait |
| Defenceman pinches | A forward covers. If nobody does, it is a 2-on-1 |
| Two attackers cross | Defenders switch or collide, by awareness and chemistry |
| Open puck | The first man goes, the second reads off him |

**Being open must pay off.** When no engine shot is due, stop the slot opening from happening, or let a defender arrive in time. When an engine shot is near, let the open man be the one who takes it, as planned in 4.2.

**Line changes:** the carrier never passes only because his shift is over. He gets the puck deep, or hands it to a player who is staying on.

### 4.14 Players with an identity

Give each player a style from the ratings and tendencies that already exist. It shifts the odds on every choice in 4.3.

| Style | You should notice |
|---|---|
| **Sniper** | Finds quiet ice, shoots fast, loves one-timers, passes less |
| **Playmaker** | Holds an extra beat, looks off defenders, feeds the slot, sometimes passes up a good shot |
| **Dangler** | Takes defenders on one-on-one, highlight plays, more turnovers |
| **Power forward** | Drives the net, shields the puck, screens, wins the wall |
| **Speedster** | Attacks wide, stretches the ice, races for chips |
| **Grinder** | Simple plays, dumps, hits, first on the forecheck |
| **Two-way forward** | Stays high, supports low, rarely caught |
| **Puck-moving defenceman** | Joins the rush, walks the line, risky first pass |
| **Shutdown defenceman** | Tight gap, stick in the lane, glass and out |

- Add a **confidence** number for the night: a goal or big play makes him try more, a bad giveaway makes him play safe.
- Add **habits**: a favourite spot, a favourite move, a linemate he looks for. Chemistry decides how often it connects.
- Pick between good options by weight, not always the top score. Better decision-makers pick the top one more often.
- Give each **team** a style from its coach, so opponents feel different too.

#### Make talent visible

1. **Choose ratings by exact name**, never by pieces of words.
2. **Use about 14 separate skills** in place of 6 blurred ones: top speed, acceleration, agility, puck control, deking, passing accuracy, vision, shot power, shot accuracy, one-timer, hockey sense, defensive reads, stick checking, strength. Add stamina for tired legs.
3. **Compare with the whole league, not tonight's game.** A superstar should stand out anywhere, and a weak team should look weak.
4. **Stretch the ends.** Average players stay close. The top 5% and bottom 5% should be obvious.
5. **Compare each player with himself too.** His strongest and weakest skills choose his style. That is how two 75s can play nothing alike.
6. **Let skill decide the contest**, not just nudge it: deking against stick checking, strength against strength, passing accuracy against distance and pressure, and speed against speed in a race.
7. **Make "star" rare**: about the top 5% of the league.

**What you should then see from three players rated 80:**

| | Sniper | Playmaker | Shutdown forward |
|---|---|---|---|
| Open at the top of the circle | Shoots at once | Waits, then finds the far side | Shoots low for a rebound |
| Carrying in against one man | Uses him as a screen | Pulls up and looks | Chips it past and chases |
| Without the puck | Drifts into quiet ice | Comes close to help | Stays above the puck |
| Defending | Leaves early for a pass | Hunts passing lanes | Closes the gap, finishes the check |

### 4.15 Trick plays

Rare enough to be special, and always caused by the situation. Each needs the right player, a real opening and a way to fail.

| Play | When | Who | If it fails |
|---|---|---|---|
| Fake shot, then pass or walk around | Defender or goalie squared up | Good hands and shot | Blocked or poked |
| Toe drag | Defender reaching | Dangler | Loses the puck in a bad spot |
| Chip past and chase | Flat-footed defender | Speedster | Race lost |
| Spin off a check | Tight on the wall | Strong balance | Pinned |
| Give-and-go | Defender watches the puck | Linemates with chemistry | Picked off |
| Slip pass through the triangle | Defender's feet are wide | Playmaker | Turnover |
| Saucer over a stick | Stick in a 2-on-1 lane | Passer | Bouncing puck |
| No-look pass | Goalie and defender lean to the shooter | High vision | Goes to nobody |
| Drop pass to a trailer | Defenders back off | Any good pair | Odd-man rush against |
| Fake one-timer, pass across | Power play | Sniper and flank | Shot lane gone |
| Bank off the net or boards to himself | Trapped behind the net | Creative | Loose puck |
| Wraparound | Goalie slow to the far post | Quick skater | Stuffed |
| Between the legs | In close, alone or beaten a man | Elite hands only | Weak shot |
| Lacrosse goal | Behind the net, time and space | Two or three players in the league | Loses it, crowd groans |

Rules:

- **Results stay the engine's.** A trick play that ends in a goal is used only when the engine already has that player scoring a matching chance. Tricks that fail or gain space can happen in the time between.
- The defender and goalie must react to it. A move nobody bites on is just the wiggle in S8.
- Limits per game keep them special: a few fakes and drags a period, a spin or no-look every game or so, a between-the-legs goal a few times a season, a lacrosse goal rarer still.
- The booth, crowd and replay all react.
- Shootouts and breakaways use the same moves (M3).

**Built:** fake shot, fake one-timer and pass across, toe drag, spin, chip off the boards to himself, give-and-go, pass through the skates, saucer, no-look pass, behind-the-back pass, drop pass, wraparound, between the legs and the lacrosse move. The special ones have a limit per night and are spaced apart.

### 4.16 Make it look like real NHL hockey

This section is about speed, motion, rhythm and the picture. It does not replace the smarter players in 4.2 to 4.15. Fast players with no plan just look like fast nonsense.

**The short answer**

1. **Play at true speed.** Nobody should ever be sped up. If you want a shorter game, skip the quiet parts.
2. **Let players skate at NHL speed, in bursts.** Today nobody can pass 17 mph, and everybody tops out the same.
3. **Get the puck off sticks.** Real NHL players hold it for just over a second. Ours carry it around.
4. **Give players weight.** Build up speed, glide, lean into turns, skate backward, stop hard.
5. **Follow the play with a camera**, and draw skaters that face somewhere, not dots.

#### What the clip shows

- **You were watching sped-up hockey.** "4x" with Broadcast pace is really **2.4 times** true speed. A normal 45 mph pass looks like 108 mph, which is why passes flash by.
- **"1x" is slow motion.** Broadcast pace multiplies everything by 0.6. The only true-speed setting is Real time at 1x.
- `[5.0s to 5.8s]` Two passes and a shot happen in 0.8 s, while the game clock drops about 4 s. No one could follow that.
- `[55.2s to 57.5s]` Nelson carries from his own blue line to the slot. His four teammates all trail behind him. A real rush has wingers driving wide at full speed.
- `[38.1s to 39.5s]` The "OTT WIN THE DRAW" banner sits on top of the players through the next pass, the shot and the rebound.
- The whole rink is always on screen, so a player is under 1% of the picture's width. His name tag is about four times wider than he is.

#### Our game against the NHL

Ours: 4 full games, one per seed, in all situations. NHL sources are listed at the end of this section. Possession figures there are 5-on-5 only, so small gaps mean little.

| Measure | Ours | NHL | Verdict |
|---|---|---|---|
| Average player's top speed | **17.0 mph** | about 22 mph | Too slow |
| Fastest player | **17.05 mph**, shared by most of the roster | 24.94 mph | No fast players exist |
| Skating time at 18 mph or more | **0%** | Bursts of 20+ mph are normal; McDavid has about 9 a game | Missing |
| Distance per 60 min, forwards | **8.0 miles** | 9.5 (Montreal, a below-average team for distance) | Low |
| Distance per 60 min, defencemen | **7.4 miles** | 8.5 (Montreal) | Low |
| Average speed carrying the puck | **7 mph** | Not found | A slow glide |
| Forward holds the puck | **2.2 s** | 1.27 s | Far too long |
| Holds in the attacking zone | **2.0 s** | 1.05 s | About double |
| Holds in the neutral zone | **2.3 s** | 1.47 s | Too long |
| Defenceman holds the puck | **1.5 s** | 1.32 s | Close |
| Forward touches per 20 min | **45** | 31 | Too many |
| Defenceman touches per 20 min | **33** | 37 | Slightly low |
| Time a skater has the puck | **62%** | about **36%** | The biggest difference |
| Passes per game, both teams | **about 780** tried, nearly all completed | about 420 completed | Too many, too easy |
| Pass speed | **45 mph** for most | Not found | No soft or hard passes |
| Shot speed | 58 mph wrist, 75 mph slap | 59.9 mph average (Montreal), 106 mph record | Average fine, no range |
| Time in the neutral zone | 19% | 17.7% (Montreal, even strength) | **Already right** |
| Average shift | 46 to 50 s | Not found; it feels normal | Leave alone |

Two of these are my own sums. The 36% is NHL possession time per player, added up for ten skaters. The 420 comes from the median forward completing 12 passes per 20 minutes and the median defenceman 17. Treat both as rough.

**What this means.** In the NHL, nobody has the puck for most of the game. It is sliding, bouncing, being chased or being fought over. In ours, somebody is nearly always gliding along with it, unbothered. This is the main reason it does not feel like hockey, and speed alone will not fix it.

#### Step 1: true speed, shorter games

Keep these two apart: **how fast players move** and **how long the game takes**.

| Mode | On the ice | Between moments |
|---|---|---|
| **Full game** | True speed | Everything shown |
| **Broadcast cut** (recommended default) | True speed | Quiet stretches and whistles skipped with a quick wipe |
| **Key moments** | True speed | Only chances, goals, fights, penalties and special teams |
| **Slow** | 0.6 speed | For studying a play. This is today's Broadcast pace |
| **Fast-forward** | 2x or more, clearly marked | For skipping ahead, not for watching |

- Today a game is about 68 minutes at true speed, or 28 minutes at 4x. A broadcast cut should land near 20 to 25 minutes. That is an estimate to test.
- The game already knows when the next chance is coming, so it knows what to skip.
- **Do not spoil goals.** If it only slows down for goals, you will know one is coming. Always include chances that miss, rushes that die and long shifts in the zone.
- Rejoin at least 8 to 10 s before the chance, so the setup is seen.
- **Stop bending time.** The live view quietly runs the clock from 0.75 to 1.6 times normal speed, and up to 2.4 while a shooter gets set. Keep it within 5%. That needs the flexible shot times in 4.2.

#### Step 2: real skating speeds

| Situation | Now, at most | Target * |
|---|---|---|
| Drifting, reading the play | 6 mph | 3 to 8 mph |
| Getting into position | 9.5 mph | 8 to 14 mph |
| Joining the rush, backchecking | 14 mph | 17 to 21 mph |
| Full sprint, average player | 17 mph | **21 to 22 mph** |
| Full sprint, elite | 17 mph | **23 to 24.5 mph** |
| Full sprint, slow defenceman | about 17 mph | 19 to 20 mph |
| Carrying the puck on a rush | 13.6 mph | 16 to 20 mph, and up to 22 for the best |
| Skating backward | Does not exist | Up to about 80% of forward speed |

- **Remove the shared speed limit.** Speed differences are calculated, then nearly everyone hits the same cap. That cap erases the Speed rating.
- **Remove the 7 mph limit near a target spot.** It is why players float in small circles.
- **Bursts, not constant speed.** A sprint lasts 2 to 4 s, then the player glides and recovers. Late in a shift, bursts get shorter and slower.
- Do not simply raise every number. A team where everyone sprints all the time looks as wrong as one where nobody does.

#### Step 3: give players weight

About 1 in 10 speed changes today is stronger than 24 ft/s², and some reach 75 to 92. A body on skates cannot do that. It is why dots seem to twitch.

| Movement | How it should behave * |
|---|---|
| Starting | Quick first three strides, then slower gains. About 2.5 to 3.5 s from standing to near top speed |
| Gliding | Speed fades slowly when not striding. Players should glide a lot |
| Turning | Faster means wider. About 10 to 12 ft radius at 10 mph, about 40 to 45 ft at 20 mph |
| Tight turn | Allowed, but costs speed |
| Hard stop | From 17 mph in about 1 s and 12 to 15 ft, with snow |
| Pivot | About 0.3 s from forward to backward, with a small loss of speed |
| Facing | Always known. Players watch the puck while skating somewhere else |
| Contact | Both bodies lose speed, and the lighter one more |

**Backward skating matters most.** A defenceman should back up in front of a rush, matching its speed, then pivot when beaten. Nothing else says "NHL" so clearly from above.

#### Step 4: a livelier puck

- **One-touch and quick plays.** Forwards should average about 1.3 s with the puck, and about 1 s in the attacking zone. Many touches should last under half a second.
- **Pass speed by choice**: about 30 mph for a soft touch, 40 to 50 for a normal pass, up to 60 for a hard seam or stretch pass. *
- **Some passes use the boards.** In one NHL study, 84% of completed passes were direct, 10% came off the boards once, and about 3% were rims.
- **Passes miss.** They bobble, hit skates, get tipped and end up behind people.
- **Shots vary.** Keep the average. Let big shooters reach 90 to 100 mph and weak backhands float.
- **The puck stays free longer.** More chips, deflections, rebounds, pucks in skates and battles on the wall.
- **Draw the puck exactly.** It should stop on a stick, bounce off a post and never pass through anyone (Phase 2).

#### Step 5: rhythm

Real hockey comes in waves. Ours moves at one steady pace.

| Beat | What it should feel like |
|---|---|
| Breakout | Quick: one or two passes, then go |
| Neutral zone | The fastest skating in the game. About 2 s to cross at 17 to 20 mph |
| Entry | A decision at speed: carry, chip or pull up |
| Attacking zone | Puck moves fast while bodies move in short bursts |
| Battle | Feet nearly stop, bodies lean, then it explodes out |
| Turnover | **Everyone reacts.** Five players turn and go. This is the most exciting second in hockey |
| Long shift | Trapped defenders visibly tire |
| Whistle | A breath, a skate-off, some pushing after a hard one |

**One rush at true speed:**

| Time | What you should see |
|---|---|
| 0.0 s | Pass broken up at the top of the circles. Both teams turn |
| 0.6 s | First pass out to a winger already moving |
| 1.8 s | He crosses his own blue line at 18 mph. The centre fills the middle, the far winger sprints wide |
| 3.5 s | Attacking blue line. Two defenders back up at his speed, about 10 to 12 ft away |
| 4.2 s | He pulls up. The far winger drives the net and drags a defender with him |
| 5.0 s | Pass to the trailing centre in the gap |
| 5.4 s | Shot in stride. The goalie is still moving across |
| 5.5 s | Rebound. Three players crash, two sticks tie up |

At today's carrying speed, that rush takes roughly twice as long and has no trailer.

#### Step 6: camera and players

**Camera**

- Follow the play from the same broadcast side. Show about 110 to 130 ft of ice instead of all 200. * That makes players about 1.7 to 2 times bigger.
- Move smoothly and stay slightly ahead of the puck. Ignore small moves, or it will make people sick.
- Pull back for stretch passes and line rushes. Push in a little when the puck settles in the zone.
- Keep a small full-rink map in a corner, and a Full rink button for coaching.
- Respect the computer's reduced-motion setting with a fixed camera.

**Players**

- Replace the dots and squares with **small pixel skaters in your house style**, standing up on the tilted ice, in real team colours with a number on the back.
- First version: 8 directions and 6 poses (stride, glide, backward, stop, shoot, battle). Goalies get their own set: set, slide, down, glove, cover.
- The stick shows forehand or backhand and points at the puck.
- **Stride speed matches skating speed.** Feet that slide without moving look fake at once.
- Add a soft shadow, snow on hard stops, and a lean in turns.
- If sprites are too much at first, a larger marker with a facing notch and a stick gives a good part of the gain.

**Less clutter**

- Name only the puck carrier, plus the player you point at. Everyone else shows a number.
- Shorten the puck trail so it appears only on passes and shots. At true speed you will not need it otherwise.
- Banners like "OTT WIN THE DRAW" go to the edge of the screen and never sit on the play.

**Sound sells speed.** Skate cuts, stick taps, a hard pass landing, boards and glass, and a crowd that rises with the rush. Tie each sound to the exact moment it happens.

#### Best order, by effect for the effort

| # | Change | Size | Effect |
|---|---|---|---|
| 1 | Make 1x true speed and the default | Tiny | Large. You can judge everything else fairly |
| 2 | Banners off the play, names only on the carrier | Small | Medium |
| 3 | Real top speeds, no shared cap, no 7 mph crawl | Small | Large |
| 4 | Follow camera | Medium | Large |
| 5 | Smaller steps, facing, backward skating, weight | Large | **Very large** |
| 6 | Quicker puck: one-touch plays, varied and missed passes | Large | **Very large** |
| 7 | Broadcast cut | Medium | Large. Replaces 4x and 8x |
| 8 | Pixel skaters | Large, mostly art | Large |
| 9 | Rhythm: transitions, battles, tired legs | Large | **Very large**, and depends on 4.2 and 4.13 |

Items 1 to 3 could be tried in a day of testing, but expect them to **expose** the bad decisions in section 3. At true speed there is nowhere to hide them. That is why 5, 6 and 9 matter most.

**How close can it get?** Close enough that, from above, a fan would recognise the breakouts, rushes, cycles and changes as real hockey. It will not look like a TV picture or a 3D game, and trying to would cost the house style.

#### Where the NHL numbers come from

- [Individual Puck Possessions, Part I](https://ecp.ep.liu.se/index.php/linhac/article/view/1208): possession time, touches and carry distance, from 2023-24 NHL tracking.
- [Part II: Speed Bursts](https://www.ida.liu.se/research/sportsanalytics/LINHAC/LINHAC25/papers/linhac25-final8.pdf): bursts with the puck. An average forward has 0.44 per 20 minutes at 20+ mph; MacKinnon has 3.35.
- [Passing metrics from tracking data](https://www.ida.liu.se/research/sportsanalytics/LINHAC/LINHAC23/papers/paper-research-tim.pdf): passes per 20 minutes, 2021-22.
- [Completed pass types](https://cs.uwaterloo.ca/~brecht/papers/passing-linhac-2022.pdf): direct, bank and rim shares.
- [Puckwired](https://www.puckwired.com/stats/nhl-fastest-skaters/): average top speed and McDavid's bursts, 2026-27 so far.
- [Edgehalla, Montreal](https://www.edgehalla.com/nhl/teams/montreal-canadiens/edge): distance, zone time and shot speed. Montreal ranks 24th in distance.
- [Elite Hockey benchmarks](https://www.elitehockeyhq.com/nhl-edge-benchmarks): fastest skater and hardest shot.

The last three are fan or training sites that repeat NHL EDGE numbers. They were not checked against the NHL's own site. Numbers marked * in this section are design targets to tune by eye, not NHL figures.

### 4.17 The pixel cartoon look

**The picture to aim for:** a 16-bit hockey game, seen from a TV camera. Chunky pixel players in real team colours, thick dark outlines, bright ice, a packed crowd.

**Players**

| Item | Rule |
|---|---|
| Size | Drawn on a 32 by 32 pixel grid, shown at exactly 2 or 3 times size. Never at uneven sizes |
| Shape | Big helmet, wide shoulders, thick gloves, clear stick. Real hockey proportions, slightly chunky |
| Outline | One thick outline in `#15112b` around everyone |
| Colours | About 12 per team: jersey, trim, pants, helmet, gloves, skin, each with one shadow shade |
| Number | On the back, readable when the camera is close |
| Directions | 8. Draw 5 and mirror 3, but keep left and right shots correct |
| Build | Three body shapes: small, medium, big. You can spot the power forward |
| Shadow | A flat dark oval under the skates |

**Animations, in order of value**

| # | Pose | Frames |
|---|---|---|
| 1 | Skating forward | 6 |
| 2 | Gliding | 1 or 2 |
| 3 | Skating backward | 4 |
| 4 | Hard stop with snow | 3 |
| 5 | Wrist shot and pass | 4 |
| 6 | Slap shot and one-timer | 5 |
| 7 | Goalie: ready, slide, butterfly, glove, cover | 2 to 4 each |
| 8 | Body check and fall | 4 |
| 9 | Goal celebration | 4 |
| 10 | Poke check, stick lift, faceoff | 2 to 3 each |

Change frames at 8 to 12 per second for the retro feel, but **move the players smoothly at full speed**. Choppy movement would only look broken.

**Rink**

- Pale blue ice with pixel scratches that build up through the period, then a fresh sheet after each break.
- Thick boards with depth, solid pixel ads, glass that catches the light.
- A real net with posts and mesh that bulges on a goal.
- Pixel fans all around the rink in team colours, who stand on a chance and jump on a goal.
- Players sitting on the benches and in the penalty box.

**Effects**

- Snow on stops, a white streak on hard shots, a spark off the post, a glass shake on big hits.
- Goals: a short freeze, the red light, crowd jump, and a big stamped GOAL in the house font.
- Keep them short and off the puck. Follow the computer's reduced-motion setting.

**Panels**

- Square corners, 3 to 4 px `#15112b` outlines, hard offset shadows and cream cards, like your newest screens.
- **Luckiest Guy** for big words and numbers, **Silkscreen** for tiny tags, **Nunito** for sentences.
- Smallest text 12 px. Anything smaller is unreadable from a chair.

**How to build it without blur**

1. Keep the rink as a still background picture.
2. Draw players, puck and effects on their own flat layer above it, with smoothing turned off.
3. Work out where each player stands on the tilted ice, then draw him upright there. Players nearer the camera are drawn last and slightly bigger, in whole steps.
4. Round drawing positions to whole screen pixels.
5. Draw each pose once and swap the colours per team. All 32 teams, plus your custom jerseys, then come from one set of art.
6. Put tags and banners on a separate layer that never tilts.

**You already have a start.** `pixelSprites.js` draws pixel art from rows of letters, and `ps2Pixel.js` turns real photos into pixel portraits. The first can hold the player art. The second can supply faces for goal cards.

**First thing to make:** one skater, 8 directions, skating and gliding only, in two team colours, on the current rink. If that looks right to you, draw the rest. If not, little is lost.

**What not to do**

- Mascot faces, giant fists, comic fights or bouncing players.
- Mixing pixel players with smooth vector players.
- Blurry shadows, glows or soft gradients on the ice.
- More labels to explain what the art should already show.

### 4.18 Make them care about the score

Two layers. **The engine** decides how many chances a push creates. **The ice** shows the push. Do the ice first, since it changes no results.

**How each situation should look**

| Situation | What you should see |
|---|---|
| Tied, early | Normal, structured hockey |
| Down 1, third period | Quicker breakouts, one defenceman pinching, two men on the forecheck, more pucks to the net |
| Down 1, last 5 minutes | Top lines nearly every shift, shorter shifts, defencemen joining, long passes, few dumps without a chase |
| Down 1, last 2 minutes | Goalie out, six attackers, everything goes at the net, desperate races and blocks |
| Down 2 | The same push, starting earlier and riskier |
| Down 3 or more | Some push, some frustration, more penalties, young players get ice |
| Up 1, late | Third forward stays high, pucks off the glass, long changes only when safe, shot blocking |
| Up 1, last 2 minutes | Pack the slot, clear it, aim for the empty net only from past the red line |
| Up 3 or more | Rolls four lines, plays simple, less urgency |
| Tied, last 2 minutes | Careful. Nobody wants the mistake |
| Overtime | Patience with the puck, then full speed |

**A push must cost something.** Pinching gives up odd-man rushes. Shorter benches tire. Hurried passes miss. Otherwise the losing team is simply better.

**Urgency, one number per team**

- Built from score, time left, period, playoffs or season, and recent goals. From 0 (relaxed) to 1 (desperate).
- It changes: speed and burst length, how close they check, how many go in deep, how soon they shoot, how much risk a pass can carry, shift length and who plays.
- It rises smoothly, so a push builds. It jumps after a goal.

**Players respond differently**

| Player | When losing late |
|---|---|
| Leader or clutch star | Wants the puck, skates harder, takes the big shot |
| Nervous young player | Rushes, throws it away, or passes up the shot |
| Grinder | Hits everything, blocks everything |
| Hot-headed player | Takes a bad penalty |
| Calm veteran | Makes the same good play as always |

The ratings already exist: clutch, composure, confidence, leadership, work ethic, big-game performance and emotional stability. On-ice movement uses almost none of them today.

**Momentum that means something**

| It rises from | It falls from |
|---|---|
| Long shifts in their zone, chances, big hits, a big save, a penalty kill, a fight won, a home crowd | A goal against, a bad change, icings, a penalty, a timeout by the other bench |

- **With it:** a bit more speed, closer checking, quicker decisions, riskier plays tried, a louder building.
- **Without it:** slower reactions, safer passes, more icings, heads down for a shift.
- It fades in 60 to 90 seconds unless they keep feeding it.
- **After a goal:** the scoring team flies for a shift. The other team either sags or answers, depending on its leaders.
- **Timeout:** really cuts the other team's momentum, rests legs and resets shape.
- **Keep it small in results.** The NHL studies I found are doubtful that momentum decides games. Let it change *how* they play a lot, and *who wins* only a little.

**Show it without a chart**

- The bench stands up. Players bang sticks. The crowd builds *before* the chance.
- Booth lines tied to what is really happening: "They have not left the zone in a minute."
- The bar should show zone time and pressure, not just shots.

**In the engine**

1. Send a real value to `score_state`, or better, adjust the chance of who gets the next attempt as the score changes.
2. Aim for a normally even team taking about **55% of attempts when trailing**, and more late in a close game.
3. Make most of the change come from the **leader sitting back**. One NHL analysis found that is the bigger part.
4. Let shots from trailing teams be a little worse on average, and give the leader more odd-man rushes.
5. Use the same rules in the live game and the quick sim.
6. Give the computer coach its own late-game plan, with or without an order from you.

**NHL sources**

- [TSN: score effects in the playoffs](https://www.tsn.ca/how-score-effects-become-more-pronounced-in-the-postseason-1.1058165): a 50% team is expected to be about 55.1% when trailing, and 57.3% in the playoffs.
- [Objective NHL](https://objectivenhl.blogspot.ca/2010/11/score-effects-and-minor-penalties.html): trailing teams at 55.2%, 2007 to 2009.
- [HockeyViz](https://www.hockeyviz.com/txt/scoreSeq): leaders sitting back matter more than trailers pushing.
- [Goalie hot-hand study](https://arxiv.org/html/2102.09689v2): no hot hand found in playoff goaltending.

These are older studies, so treat 55% as a good target and not an exact current number.

---

## 5. The play library

Start small. Fifteen plays done well beat fifty half-done.

| Group | First plays to build |
|---|---|
| Breakout | Up the wall, D-to-D, wheel behind the net, quick pass to the centre |
| Neutral zone | D-to-D regroup, stretch pass, chip and chase |
| Entry | Carry wide and delay, middle drive with trailer, dump and forecheck |
| Offensive zone | Low cycle, low-to-high point shot, behind-the-net feed |
| Rush | 2-on-1, 3-on-2 |
| Next | Set faceoff plays, 1-3-1 and umbrella power plays, breakaway moves |

Each play lists: when it can be used, who does what, the steps, how it can fail, and which engine chances it can finish with.

**Built:** six breakouts, regroups and stretch passes, carried and dumped entries, seven attacking-zone plays, five power play shapes, three penalty kill shapes and three forechecks, all as data in `backend/services/live_plays.py`.

### Which play leads to which shot

| Engine chance | Setups that should lead to it |
|---|---|
| `POINT_SHOT` | Low-to-high, faceoff win, D-to-D walk with a screen |
| `ONE_TIMER`, `PP_ONE_TIMER` | Cross-ice feed, behind-the-net feed, umbrella |
| `NET_FRONT` | Tip, jam play, pass to the back post |
| `HIGH_DANGER_SLOT`, `SLOT` | Cycle feed, turnover in the slot, trailer |
| `RUSH_MEDIUM` | With `odd_man_look`: 2-on-1 or 3-on-2. With `gap_held`: a defended rush, shot from outside (R5) |
| `SH_RUSH` | Steal at the point, 2-on-1 |
| `REBOUND` | A scramble off a loose puck near the net. A true second shot only works when the previous shot can be moved next to it (R2, R3) |
| `LOW_DANGER_PERIMETER` | Wide rush shot, sharp angle, shot for a change |

Use the raw engine value (`chance_raw`) for this, plus the assists on goals, so the passes you see match the box score.

### Tactics you should be able to see

| Setting | Aggressive | Passive |
|---|---|---|
| Forecheck | 2-1-2, defencemen pinch, more turnovers and more odd-man rushes against | 1-4, waits at the red line |
| Defence | Man on man, high pressure on points | Packs the slot, gives up outside shots |
| Shot selection | Confirm intent, then shoots early and often | Confirm intent, then waits for the better look |
| PP style | Shooting and net traffic | Patient movement |
| PK style | Pressures the puck, shorthanded chances | Tight box |

Shot selection needs a check first: in the engine, `passive` **raises** offence and `aggressive` lowers it, so the picture must match that meaning.

### Ratings you should be able to see

| Rating | Effect on the ice |
|---|---|
| Speed, acceleration | Wins races, backs defenders off |
| Agility | Tighter turns, better pivots |
| Hands | Holds the puck under pressure, receives hard passes |
| Passing, vision | Faster and more accurate passes, sees more options |
| Offensive sense | Better routes, quicker decisions |
| Defensive sense | Better gaps, holds coverage, reads passes |
| Strength, checking | Battles, hits, net front |
| Fatigue | Slower, later reactions, worse passes |

---

## 6. Build order

**Status: every phase has been built.** The list stays as a record of the order. Exceptions are in section 13.

Each phase should be playable and better than the one before it. Do not start the next until the checks pass.

### Phase 0: Measure first

- Turn the headless script used for this review into a permanent gameplay report.
- Record the numbers in section 7 across several seeds.
- Add a check that results are identical before and after each phase (same score, shots, scorers, penalties).

### Phase 1.0: Fix the broken buttons

Do this first. It is small, separate from everything else, and affects games you play today. **It will change results when these orders are used, because they will finally work.**

1. **K1** Read the current line and pair from the engine's real rotation. Fixes Shorten bench, Next line, Next pair, Timeout and probably Double shift.
2. **K4** Run the CPU coach whether or not you gave an order.
3. **K6** Add the off switch and show what is active.
4. **N1** Drop captions that are late in game time.
5. **O1** Fill in ice time and faceoffs after "Sim to end".
6. **Q3, Q4, O4** Correct the help, leave-game and PDO text.
7. **L4** Name the team with the empty net.
8. **4.16** Make 1x true speed and the default. Rename today's Broadcast pace to Slow. This changes no results.

Add one test per order that checks who is on the ice afterwards. That would have caught K1.

### Phase 1A: Reconnect what is already there

These are small, and they matter more than they look:

1. **R11, S12** Return `diq` from `_traits`, and use `phys` in contests. Add fatigue to speed and reaction. Pick ratings by exact name, and compare with the league instead of tonight's lineup.
2. **R4** On goals, steer the puck through the real assisters.
3. **R5** Only show an odd-man rush when the engine says it was one.
4. **R6** Send a real screener when the shot is tagged as screened. Start the blocker near the lane.
5. **R9** Check passes along their whole path. Do this together with better pass choices, or completion will fall too far at once.
6. **R7, R8** Replace the hard zero on steals with a low chance, and raise it as Phase 4 gives the planner a way to recover. Removing it completely before then would cause more forced shots and fake whistles.

### Phase 1B: Quick fixes to what exists

Small changes, big visible improvement:

1. **A1** Only pre-position the shooter when his team has the puck and the final play is near.
2. **H1, H2** No changes while attacking with the puck in the zone or while trapped. Allow them on a dump-in, a clear, or with possession in the neutral zone.
3. **G1** Drop the puck only when both centres and wingers are set, with a time limit and faster skating to get there.
4. **G2** Send the draw to where a teammate actually is.
5. **B6** Make the net solid. Rims follow the boards.
6. **B7** No dump before the red line unless short-handed, or trapped or tired.
7. **D1** One defenceman takes the carrier on every rush.
8. **D5** Check and correct breakaway positioning.
9. **G4** Highlight the correct dot.
10. **J1** Count a shot when the shot happens.
11. **J3** Fix left and right.
12. **I3** Hide the puck during whistles.
13. **S1** Stop the change timer forcing a pass. Get it deep, or give it to a player who is staying on.
14. **S9** Let a player decide as soon as the puck arrives, sooner for smart players, so one-timers and one-touch passes exist.
15. **S3** An open man in the slot attacks the net instead of returning to his route.
16. **S5** Choose between good passes by weight, not always the top one.
17. **T1** Players keep a job until the zone or possession changes. Give power play spots to the best player for each one.
18. **T7** Pick the default power play style from the coach.
19. **U4, U6, U7** Fix white on white, the cut-off edges and the labels over the play. Move "Estimated positions" to Help.

### Phase 2: Physics and frames

- Smaller steps, full-path puck checks, exact pass and shot events, facing and pivots.
- Interceptions, deflections, knock-downs and bad passes become possible.
- Real top speeds with no shared cap, bursts and gliding, wide turns, hard stops and backward skating (4.16, steps 2 and 3).
- Keep the clock within 5% of true speed once flexible shot times exist (Phase 4).

Do this before the new player logic. Good decisions cannot be seen, or tuned, at two frames a second.

### Phase 3: Defending, loose pucks and battles

- Jobs tied to an opponent, lane or area instead of the puck (T2), and support on loose pucks (T6).
- Roles that stick, gap control, first/second/third man, races to where the puck will be, board battles, hits.

Defending comes before attacking on purpose. Attacking plays only look good when they have to beat something.

### Phase 4: Possession planner and first plays

- Backward planning from the shot, the first fifteen plays, flexible shot times, grouped pressure and assist casting.
- Move the useful parts of the unplugged library (R10) into the new one, then delete the old path.
- Remove the steal and loose-puck locks for good (R7, R8).
- Remove the stalling, puck snapping, script whistles and most fake shots.

### Phase 5: Puck decisions and off-puck movement

- Option scoring, passes to space, support routes.
- Team urgency from score and clock, momentum players react to, and different responses by player (4.18). View only, so results stay the same.
- Shooting hand (T4), defencemen joining (T5).
- Quicker puck: one-touch plays, shorter holds, varied pass speeds, passes off the boards (4.16, step 4).
- Notice, read and commit for every player (4.13), with mistakes.
- Separate skills, player styles, habits, confidence and team styles (4.14).
- First trick plays: fake shot, toe drag, give-and-go, saucer over a stick, drop to a trailer (4.15).

### Phase 6: Goalies, shots and rebounds

- The remaining trick plays, with goalie reactions (4.15).
- Goalie states with real travel time (R13), shots taken in stride (R12), screens, tips and scrambles.

### Phase 7: Special teams, faceoff plays and tactics

- Power play and penalty kill shapes (L1), set draws, visible tactic settings.
- Overtime 4-on-3 and shot spacing (M1, M2), shootout moves and shooter choice (M3, M4).
- Tactics with real trade-offs (K3), and empty-net scoring (L2), if you choose them in section 10.
- Score effects in the live engine (V1, V2) and a late-game plan for the computer coach (V6), if you choose decision 12.

### Phase 8: Presentation

- Follow camera, small rink map and Full rink button. It does not depend on other phases, so it can be done earlier.
- **The pixel cartoon look (4.17).** Start with one test skater. The flat, blur-free player layer (U2, U3) comes first and can be built any time after Phase 2.
- Match the live screen to the newest house style (U5), and move its styles to their own file (U10).
- Until the pixel skaters are ready: larger markers, facing arrow, numbers, solid fills that contrast with the ice.
- Names on the puck carrier only, and banners at the edge of the screen.
- Broadcast cut and Key moments modes, in place of 4x and 8x for watching.
- Captions built from what happened on screen (4.10).
- Player numbers (Q1), replays at every speed (Q2), overlaps (Q5), momentum (O2), penalty names (L5).
- Update existing art in the current house style.

---

## 7. How to know it is fixed

Targets marked * are design goals to tune by eye, not official NHL figures.

| Check | Before | Target | After |
|---|---|---|---|
| Engine results changed by the live view | Must be 0 | **0** | 0, in 5 games played three ways |
| Puck moved without a pass, shot, touch or bounce | About 3 long snaps per game | **0** | 0 |
| Puck through the net or a goalie | Happens | **0** | Solid net; not counted again |
| Whistles with no visible reason | 6 per game | **0** | 0 by rule |
| Shooter waiting up ice while his team defends | 27% | **Under 2%** * | Built; not measured again |
| Pass completion | 97.6% | **75 to 85%** * | 74 to 77% |
| Interceptions and deflections | 0.5% | **6 to 12%** * | 7 to 9% |
| Unscheduled shots | 97 per game | **10 or fewer** * | 0 by rule |
| Alone in the slot with the puck | 114 s per game | **Under 25 s** * | 25 s |
| No defender in front within 25 ft, neutral zone | 59% | **Under 25%** * | Built; not measured again |
| Loose puck, nobody within 25 ft | 27% | **Under 10%** * | Built; not measured again |
| Centre not at the dot | 18% | **0** | Built; not measured again |
| Short a man in own zone because of a change | 29% of short time | **Under 5%** * | Short about 1% of all play |
| Visible hits | About 2 per game | **25 to 45** * | 30 to 58 |
| Offsides | 0 | **2 to 6 per game** * | **6 to 10** |
| SOG delay after a shot | Several seconds | **Under 0.3 s** | Counts at the shot |
| Last pass on assisted goals comes from the primary assister | 13% | **Over 95%** | By design; not counted again |
| Puck carrying where a steal is impossible | 39% | **0** | 0 by rule |
| Defender contacts with passes that the game notices | 11% | **Over 99%** | Built; not measured again |
| Screened shots with a body in the lane | 33% | **Over 90%** | Built; not measured again |
| Blocker more than 6 ft off the lane | 28% | **Under 5%** * | Built; not measured again |
| Defended rushes shown as odd-man rushes | At least 71% of those shown | **0** | Built; not measured again |
| Median shooter speed at release | 2.6 ft/s | **8 ft/s or more, except point shots and one-timers** * | Built; not measured again |
| Zone entries with nobody within 12 ft | 53% | **Under 30%** * | Built; not measured again |
| Median passes per possession | 1 | **2 to 3** * | Built; not measured again |
| Passes forced by a line change | 28% | **0** | Built; not measured again |
| Passes straight back to the last passer | 21% | **Under 8%, mostly planned give-and-gos** * | Built; not measured again |
| Open in the slot: shoots, or attacks and then shoots | 31% shoot | **Over 80%** * | Built; not measured again |
| Open slot teammate gets the puck | 19% | **50 to 70%, by vision** * | Built; not measured again |
| Attacking zone, tight pressure: just keeps skating his route | 84% | **Under 30%** * | Built; not measured again |
| Best hands against worst hands, beating a man | 25% against 23% | **About 45% against 15%** * | Built; not measured again |
| Perfect team against worst team, pucks won back | 972 against 971 | **At least 1.5 to 1** * | Built; not measured again |
| Skills that affect play on the ice | About 4, blurred | **About 14, separate** | 25, separate |
| Forwards treated as stars | 32% | **About 5%** * | Built; not measured again |
| Skaters rated 74 or 75 overall | 46 to 48% | **Under 20%** *, if you choose to change it | 7% |
| Pass share, playmakers against snipers | No difference by rating | **At least 15 points apart** * | Built; not measured again |
| One-timer chances shot within half a second or so | 4% | **Over 90%** | Built; not measured again |
| Shots with no pass in the last 6 s | 28% | **Under 20%** * | Built; not measured again |
| Trick plays tried | 0 | **3 to 8 per game, most of them small** * | 6 |
| Playback at 1x | 0.6 of true speed | **True speed** | True speed |
| Average player's top speed | 17.0 mph | **21 to 22 mph** | About 21 mph |
| Gap between fastest and slowest skater's top speed | Almost none | **4 mph or more** * | About 4 mph (19.2 to 23.8) |
| 20+ mph bursts with the puck, average forward, per 20 min | 0 | **0.3 to 0.6** | Built; not measured again |
| Distance per 60 min, forwards / defencemen | 8.0 / 7.4 miles | **9 to 10 / 8 to 9 miles** | Built; not measured again |
| Forward's average hold | 2.2 s | **1.2 to 1.5 s** | 1.1 s, all skaters |
| Average hold in the attacking zone | 2.0 s | **1.0 to 1.3 s** | Built; not measured again |
| Share of time a skater has the puck | 62% | **35 to 45%** | **57 to 59%** |
| Completed passes per game, both teams | About 760 | **400 to 480** | **About 1,010 to 1,110**, short ones included |
| Speed changes no skater could make | About 1 in 10 | **0** | Built; not measured again |
| Clock speed against true speed | 0.75 to 1.6, and 2.4 at times | **0.95 to 1.05** * | True speed |
| Fourth line on ice after Shorten bench | Same as normal | **0% at even strength** | Under 8% in the test |
| Ordered line comes out, for every line | 9% for F1 | **100%, by the next safe change** | All 7 units in the test |
| Ordering a line changes the defence pair | Always, for F2 to F4 | **Never** | Never |
| CPU goalie pulls depend on your orders | Yes | **No** | No |
| On-target empty-net shots kept out | 72% | **0** | 0 by rule |
| Captions that are false when spoken | Up to 41% at the longest delay | **Under 2%** * | Built; not measured again |
| Faceoff winner not on the ice | 14% | **0** | 0 by rule |
| Skater minutes after "Sim to end" | About 427 | **About 600** | Filled to the final horn |
| Players without a number | All | **0** | 0 |
| Skater more than 15 ft from his job | 50% | **Under 15%** * | Built; not measured again |
| New job handed to a forward, per minute, same zone and possession | 22 | **Under 4** * | Built; not measured again |
| Someone at the net while carrying in the zone | 29% | **Over 65%** * | **48 to 57%** |
| Best one-timer in the one-timer spot on the power play | By luck | **Always, when he is on the ice** | **74 to 78%** of the time there or with the puck |
| Shot attempts for an even team when trailing | About 50.6% | **About 55%**, if you choose decision 12 | **About 51.6%** |
| Losing team's skating speed against its own normal, last 5 minutes | No higher | **At least 8% higher** * | Built; not measured again |
| Losing team's forecheck, last 5 minutes | Same as the leader's | **One more player in deep** * | Built; not measured again |
| Players affected by momentum | None | **All, by personality** | All |
| Momentum's effect on who wins | None | **Small** * | Built; not measured again |
| Live game and quick sim use the same score rules | No | **Yes** | Yes |
| Moving names and players are sharp | No | **Always** | Yes |
| Player outline against the ice, contrast | White on white for the fill | **At least 4.5 to 1** | Built; not measured again |
| Pixel art drawn at uneven sizes | No art yet | **Never** | Never |
| Overtime penalties shown at the right strength | No | **Always** | Built; not seen on screen |

Bold means below target. "By rule" means the code no longer allows it. The numbers come from three full games (seeds 7, 11 and 23) with `backend/scripts/live_gameplay_report.py`. "After" for ratings and score effects comes from larger samples taken earlier in the build.

**Watch test.** Mute the sound, hide the captions and watch five minutes at 1x. You should be able to say:

- which team has the puck and what it is trying to do
- why each shot happened
- why each possession ended
- which players are the best ones out there
- which team is playing the aggressive forecheck
- who is losing, late in a game, **with the scoreboard hidden**
- who the fastest skater is, just from the way he moves
- which player is the sniper and which is the playmaker, **with names and numbers hidden**

If you cannot, the phase is not done, whatever the numbers say.

---

## 8. Where the work lands

| File | What it does now |
|---|---|
| New: `backend/services/live_hockey.py` | The hockey: decisions, passing, defending, battles, hits, goalies, and lining up the engine's shots |
| New: `backend/services/live_plays.py` | The play library |
| New: `backend/services/live_skills.py` | Ratings against the league, styles, confidence, urgency |
| New: `backend/services/live_physics.py` | Skating, puck, boards, net |
| New: `backend/services/sweater_numbers.py` | Player numbers |
| `backend/services/live_motion.py` | Frames, line changes, shifts, faceoffs, stoppages |
| `backend/services/player_tracking_sim.py` | Orders, clock, shootout, captions, momentum, status data |
| `backend/services/live_analytics.py`, `live_calls.py`, `booth_stories.py` | Stats, call text, stories |
| `SimEngine/app/sim_engine/engine.py` | Empty nets, tactics, score effects, overtime |
| `SimEngine/app/sim_engine/entities/player.py` | Lower minimum rating |
| `frontend/src/screens/SimTracker.js` | The live screen |
| New: `frontend/src/components/live/pixelRink.js` | Pixel rink, players and camera |
| New: `frontend/src/components/live/liveReel.js` | Broadcast cut, key moments, replays |
| New: `frontend/src/styles/live-game.css` | Live screen styles |
| New: `backend/scripts/live_gameplay_report.py` | Measures the hockey |
| New: `backend/tests/test_live_gameplay.py` | Results never change, every line order works, the hockey stays in range |

`backend/services/live_play.py` is the old play code. Only the old fallback motion code still uses it.

## 9. Risks

| Risk | Protection |
|---|---|
| Live view changes results | Identical-result check in every phase |
| More frames slow the browser or server | Compact frames, performance limit tested at 8x |
| Flexible shot times break penalties or periods | Hard limits in 4.2, tested on every strength change |
| Better defending makes it impossible to reach the scheduled shot | Planner re-plans early; easier plays when time is short |
| Coaching orders mid-game change the upcoming script | Throw away the unplayed plan and build again from current positions |
| Fixing orders, tactics or empty nets changes game balance | Expected. Measure scoring before and after, and ship each one separately |
| The same seed gives different games between runs (Q6) | Run identical-result checks inside one run, or from one saved franchise |
| Too many plays too soon | Fifteen first |
| Faster players make clumps form faster | Fix positioning (Phases 1B and 3) alongside speed |
| A moving camera makes people sick or hides plays | Slow, smooth moves, a Full rink button and a fixed option |
| Score effects cause too many comebacks | Balance across many games. The push must cost odd-man rushes |
| Skipping quiet parts gives goals away | Always include chances that fail |
| Trick plays become a gimmick | Limits per game, strict triggers, and a real cost when they fail |
| Styles turn into stereotypes | They shift the odds. Every player can still make every normal play |
| Turning on real interceptions drops completion too far | Ship it with better pass choices and watch the completion target |
| Changing the engine's 12 second floor shifts scoring | Leave it alone unless you choose option B in section 10 |

## 10. Decisions

You asked for everything to be built, so the recommended answer was used for each one. All of them can still be changed.

| # | Decision | Used |
|---|---|---|
| 1 | Shot times | May move by about 6 s. Order, period and strength never change |
| 2 | Visual hits | Shown live, never in season stats |
| 3 | "Aggressive" shot selection | Shoots early and often. "Passive" waits |
| 4 | Possession fix | A, view only |
| 5 | Empty net | Really empty |
| 6 | Tactics | About 5 to 8%, with a cost |
| 7 | Flashiness | Realistic |
| 8 | Shorter games | Broadcast cut at true speed, about 24 minutes |
| 9 | Camera | Follows the play, with a small map and a Full rink button |
| 10 | Players | Pixel skaters |
| 11 | Lowest ratings | Minimum lowered from 74 to 64 |
| 12 | Trailing teams | Take more shots |

The original questions:

1. **Can shot times move by up to about 6 seconds?** Recommended: yes. Results stay the same, and it is the best single cure for forced play.
2. **Should visual hits count in player stats?** Recommended: no, not until the engine tracks hits itself.
3. **What does "aggressive" shot selection mean?** The engine currently gives `passive` the higher offence value.
4. **How far should the possession fix go?**
   - **A. View only.** The planner builds possessions around the engine's shots. Results and balance stay exactly the same. Recommended.
   - **B. Engine too.** The engine itself generates possessions, so rebounds and pressure are real and count. This is the best hockey, but scoring, shots and ice time would all need rebalancing, and it affects every simulated game, not only live ones.

   Start with A. The planner's possession format can later be filled by the engine if you want B.
5. **Should an empty net really be empty?** Recommended: yes. Pulling the goalie becomes a true gamble, but late-game scoring rises in every simulated game, so it needs a balance check.
6. **How strong should tactics be?** They currently move expected goals by about 1%. Recommended: roughly 5 to 8%, always with a cost, so the choice matters without deciding games alone.
7. **How flashy should it be?**
   - **Realistic.** Small moves often, wild ones very rarely. Recommended.
   - **Arcade.** Two or three times as many trick plays, for fun. Results still stay the engine's.
8. **How should a game be shortened?** Recommended: a broadcast cut at true speed as the default, with fast-forward only for skipping ahead.
9. **Follow camera or full rink?** Recommended: follow the play, with a small map and a Full rink button.
10. **Pixel skaters or better markers?** Recommended: pixel skaters, following 4.17, with better markers as the first step. The art is the main cost.
11. **Should depth players' overall ratings be spread out (S13)?** Recommended: yes, by lowering the minimum from 74 to about 62 to 65, but on its own. It touches contracts, trades and results. The on-ice fix does not need it.
12. **Should losing teams really create more shots?** Recommended: yes, near the NHL level, in its own update with a balance check. It changes the results of games you watch live. The visible urgency can ship first without it.

---

## 11. What was checked

**The review:**

| Area | How | State |
|---|---|---|
| The clip | Watched as frames, with key moments at 3 to 5 frames a second | Done |
| Skating, passing, shooting, defending, faceoffs, changes | Code read and measured | Done |
| Reads, reactions, pass and shot choice, player differences, trick plays | Code read, 18 games measured | Done |
| Score, urgency and momentum | Code read, 320 games of shots, 8 live games of movement | Done |
| Whether each position does its job | Code read, 4 games measured | Done |
| Live screen styling | Clip stills and the live game's style rules | Done. The app itself was not opened, so the causes of U2 and U6 still need a check in the browser |
| How talent reaches the ice | Code read, 4 leagues and 8 best-against-worst games | Done. The minimum-rating cause was checked in 1 league |
| Power play, penalty kill, penalties | Code read and measured | Done |
| Overtime and shootout | Code read, 6 overtime games including 2 shootouts | Done, small sample |
| Playoff overtime | Not run | **Not checked** |
| Coaching orders and tactics | Code read, each main order tested | Done. Double shift and Shuffle lines were read, not tested |
| CPU coach | Code read and measured | Done |
| Stats, momentum, analytics | Code read, ice time and faceoffs measured | Done |
| Captions | Code read and measured, English only | Done. Other languages were only skimmed |
| Booth stories and call text | Structure and part of the text | **Partly checked** |
| Voices, crowd and effects | Code read, not listened to | **Partly checked** |
| Optional AI booth | Code read, never switched on | **Partly checked** |
| Screen, controls, help, replays | Code read, plus what the clip shows | Done. The app itself was not opened |
| Speed and data size | Server measured | Done. Browser drawing speed was not measured |
| Speed and look against the real NHL | Clip studied frame by frame, 4 games measured, 7 outside sources | Done. NHL pass speed and average carrying speed were not found |
| Old fallback motion code | Only used if the main motion code fails to load | **Not checked** |

**The build:**

| Check | Result |
|---|---|
| Results the same however you watch | 5 games, each played three ways, all identical |
| New test file | 10 of 10 pass |
| Other backend tests that touch live games or the engine | Same passes and failures as the old code. The failures were there before |
| Frontend tests | 21 of 21 pass |
| Regular play, all panels, replays, final screen, commit | Watched in a browser |
| Overtime and a shootout, start to finish | Watched |
| Power play and empty net | Seen |
| Screen sizes | 1920, 1600, 1366 and a 390 pixel phone |

## 12. Found while building

Not in the review, now fixed:

- **Shifts were too long.** About 1 in 5 lasted over 75 s, and some men stayed on for two minutes. The usual shift is now 39 to 44 s, and about 1 in 10 goes over 75 s.
- **A late shot could slip past a penalty** called just after it, which swapped the two events.
- **Leaving and coming back** left the screen stuck on "Loading play".
- **The shootout was labelled "OT 3 on 3".**
- **Coming back late** showed zeros on the period card and a false "shutout".
- **Light away colours** (Boston gold, Los Angeles silver) could not be read on white.
- **Six skaters with the goalie out** were labelled as a power play unit.
- **"Opening faceoff"** was shown after goals.
- **The wrong team got the puck off a won draw** about 4 times in 10. Now about 4 in 100.
- **Phone layout:** the score was cut off, buttons overlapped and players were tiny.
- **Bodies jumped** when a player was bumped into the net.

## 13. Still open

**Below target:**

| What | Now | Target | Why |
|---|---|---|---|
| Time a skater has the puck | 57 to 59% | 35 to 45% | Shorter holds were tried. They added passes and hardly moved this number |
| Completed passes | About 1,050 | 400 to 480 | Counts every short touch pass, which the NHL figure does not |
| Someone at the net | 48 to 57% | 65% | Forwards leave the net to support the puck |
| Offsides | 6 to 10 a game | 2 to 6 | |
| Shots by trailing teams | 51.6% | 55% | Pushing further would need more balance testing |
| Shifts over 75 s | 6 to 13% | Near 0 | The engine names who is out for each shot. During penalties, units only change when the engine changes them, so some stay on for up to 2 minutes |

**Left on purpose:** real rebounds and shots closer than 12 s apart (R1 to R3). They need the engine to create possessions, which changes scoring in every game. That is option B in decision 4.

**Good to know:**

- An order can take up to about 30 s to show, because the next stretch of play is already loaded.
- The lower minimum rating only applies to new leagues.

**Not checked:** playoff overtime, the 4-on-3 overtime label on screen, captions in other languages by a native speaker, voices and crowd by ear, and the optional AI booth.
