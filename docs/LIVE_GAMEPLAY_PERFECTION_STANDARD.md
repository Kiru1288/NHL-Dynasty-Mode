# Live gameplay: the perfection standard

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

24 Dec 2026. Written as a review, before the fixes.

This is about the hockey itself: how players move, form, attack, defend, pass, shoot and change. Everything around it (jerseys, presentation, screens, results) is in [LIVE_GAME_PERFECTION_STANDARD.md](LIVE_GAME_PERFECTION_STANDARD.md). This file is the long version of its section C.

## The short version

**The players don't recognise situations.** They have good set plays for a settled attack, and a set of breakouts. They have nothing for a breakaway, a 2 on 1 or a 3 on 2. The attackers don't know they have a numbers advantage, the defenders don't know they are outnumbered, and the goalie plays every rush the same way.

The clearest proof, from nine full games at 5 on 5:

| Carried into the zone as | Per game | Ends in a shot within 8 s | Goals in 9 games | Typical shot distance |
|---|---|---|---|---|
| Alone, nobody level or in front (1 on 0) | 13.3 | **31%** | 1 from 120 | 32 ft |
| 2 on 0 or better | 5.0 | 62% | 1 from 45 | 33 ft |
| 2 on 1 | 5.9 | **38%** | 1 from 53 | 47 ft |
| 3 on 1 or better | 2.1 | 58% | 1 from 19 | **53 ft** |
| 3 on 2 | 8.1 | 34% | 1 from 73 | 34 ft |
| Even numbers or worse | 58.8 | **36%** | 5 from 529 | 32 ft |

A 2 on 1 is worth no more than walking into five set defenders. In real hockey those are the best chances of the night.

**Three causes sit under most of this file:**

1. **Shots are decided before the play.** The game engine picks the shooter, time and result. The live game then moves players around until that moment. A man alone in the slot won't shoot unless a shot was already booked for him: "shoot" is not one of his choices (`live_hockey.py:885`).
2. **Nobody counts numbers.** No code asks "how many of us, how many of them, who is beaten?" for attackers, defenders or the goalie.
3. **Everyone always follows one man or one spot.** Players trail their check or circle near a spot. They don't hand off, support, hold a gap, or read the next play.

## How to read this

- **Measured**: counted over nine full recorded games (seven with real rosters, two with a standard test league)
- **Seen**: watched on screen, or drawn from above from the recorded positions (27 sample plays)
- **Code**: read in the code
- **Level 1** breaks the hockey. **Level 2** looks wrong to a fan. **Level 3** is polish.
- **Done when** is a test somebody can run.

Real-hockey targets with "about" are my hockey judgement, not official figures. Public numbers for rushes are thin. One [fan-tracked count](https://www.arcticicehockey.com/2-on-1s-breakaways-and-shootouts-1550397407/) had breakaways scoring on about 26% of shots and 2 on 1s on about 20%, from a small sample.

---

## 1. Rushes and breakaways

### 1.1 Breakaway (1 on 0)

**Perfect: the shooter** goes flat out until the hash marks, then picks a plan that suits him: shoot in stride, deke to the backhand, go five-hole, or change speed. He always finishes. The only ways out are a shot, a lost handle, a stick from behind, or a penalty.
**Perfect: the chaser** skates straight at the inside shoulder, lifts the stick or dives, and may take a hook that gives a penalty shot.
**Perfect: the goalie** comes out past the top of the crease, then backs in at the shooter's speed and reacts to the move. He sometimes gambles with a poke check.

| # | Today | Level | Done when |
|---|---|---|---|
| R1 | **Measured.** Only 31% end in a shot. 31% lose the puck. The rest pull up, circle, pass back or leave the zone | 1 | At least 85% of clean breakaways end in a shot, a deke attempt, a stick check or a penalty |
| R2 | **Measured.** He slows down when he should attack: about 20 mph at the blue line, 15 mph a second and a half later. Carriers are capped at 74% of top speed in the attacking zone (`live_hockey.py:787`) | 1 | He keeps at least 90% of his speed until he starts his move |
| R3 | **Seen, code.** He is steered away from the net. If no shot is booked for his team in the next 8 s, the slot is marked as somewhere to avoid (`live_hockey.py:764`) | 1 | With nobody ahead, the net is always his target |
| R4 | **Measured.** The chances the live game labels "breakaway" mostly aren't. 55% have a defender in front of the shooter, 39% have one within 6 ft and 20% are blocked | 1 | The label only shows with no defender between him and the net |
| R5 | **Measured.** Those chances are worth an average 5.5% to score, close to any other shot. 2 of 49 went in | 1 | About 25 to 30% on clean ones |
| R6 | **Measured, code.** The goalie stays about 5 ft out from first to last. There is no challenge, retreat or poke check (`live_hockey.py:2112`) | 1 | Depth clearly goes out and then in, on every breakaway |
| R7 | **Code.** The move is drawn from a list by chance and skill. Goalie position and shooter's hand don't affect it | 2 | Move, hand and goalie position explain the result on replay |

### 1.2 Two on none, three on none

**Perfect:** the men spread 15 to 25 ft apart and stay level. The carrier holds it until the goalie commits, then there is one pass, sometimes two, and a quick finish into an open side. Overpassing happens, but rarely.
**The goalie** must respect the shooter, then push across. He is usually beaten.

| # | Today | Level | Done when |
|---|---|---|---|
| R8 | **Measured.** 38% end with no shot at all | 1 | Under 10% |
| R9 | **Measured.** 44% are over without a single pass | 1 | About three in four have a pass or a clear fake |
| R10 | **Measured.** The second man trails. A second after the line he is typically 19 ft behind the puck, so he isn't an option | 1 | Second man level with the puck, or slightly ahead of it, by the hash marks |
| R11 | **Measured.** 1 goal from 45 | 1 | About 35 to 45% score |

### 1.3 Two on one

**Perfect: the attackers.** Carrier on the outside with his head up, partner wide and driving for the far post. Speed first. By the top of the circle he reads the defender: if the defender comes to him he passes, if he stays in the lane he shoots. A shooter looks to shoot, a playmaker looks to pass.
**Perfect: the defender.** He stays in the middle, a stick in the passing lane, and backs in without crossing over. He gives the outside shot to the goalie. Low in the zone he may slide to take the pass away. He never chases the carrier to the wall.
**Perfect: the goalie** owns the shooter, set and square, and trusts his defender with the pass.
**Perfect: the first man back** takes the trailing or far attacker, not the puck.

| # | Today | Level | Done when |
|---|---|---|---|
| R12 | **Measured.** 38% end in a shot, against 36% with even numbers. No advantage | 1 | At least 70% end in a shot |
| R13 | **Measured.** Typical shot is from 47 ft | 1 | Median inside 25 ft |
| R14 | **Measured.** 43% have no pass. Nobody makes a shoot-or-pass read | 1 | About half pass, and the choice follows what the defender does |
| R15 | **Measured.** The partner is about 21 ft behind the puck a second in, and only level after two | 1 | Partner level by the top of the circles, 20 to 30 ft wide |
| R16 | **Measured, code.** The defender follows a man. He is between carrier and partner in 62% of cases, by luck and not by a rule | 1 | In the lane at least 90% of the time until the hash marks |
| R17 | **Code.** The goalie doesn't know the pass belongs to the defender. He moves on every pass by the same formula | 2 | On a shot he is set. On a completed pass he is visibly late |
| R18 | **Code.** No sliding block, no poke at the pass, no saucer pass over the stick chosen because of it | 2 | Each is seen a few times in 20 games |

### 1.4 Three on one, three on two

**Perfect, 3 on 2:** puck to the middle or wide early. One man drives the net and takes a defender with him, one stays wide, the third trails high for the drop pass. That triangle makes the space.
**Perfect, defenders:** stay inside the dots, close together and stay up. One takes the puck side, the other guards the middle and the net drive. The first forward back takes the high man.
**Perfect, 3 on 1:** quick and wide, one or two passes, a finish at the net.

| # | Today | Level | Done when |
|---|---|---|---|
| R19 | **Measured.** 3 on 2: 42% lose the puck, more than with even numbers (37%) | 1 | Under 25% lost |
| R20 | **Seen, code.** No drive, wide and trailer roles. Once over the line, all five switch to a settled-zone play such as a cycle (`live_hockey.py:433`), so the rush dies there | 1 | In 20 random 3 on 2s a viewer can name the three jobs |
| R21 | **Measured.** 3 on 1: shots come from 53 ft and 58% have no pass | 1 | Median inside 25 ft, with at least one pass in most |
| R22 | **Code.** Outnumbered defenders keep playing man to man and split apart | 1 | Both stay inside the dots until help arrives |

### 1.5 Even rushes: 1 on 1, 2 on 2, 3 on 3

| # | Perfect | Today | Level | Done when |
|---|---|---|---|---|
| R23 | On a 1 on 1 the carrier tries to beat him wide, pull up, or shoot through him | **Code.** One generic deke with a cooldown (`live_hockey.py:1099`) | 2 | At least four clearly different moves, by player type |
| R24 | On a 2 on 2 the attackers cross, drop or give and go to force a mistake | **Code.** Give and go exists, at most twice a game. No cross and drop off the rush | 2 | Seen several times a game |
| R25 | When nothing is there, they stop up at the half wall, chip it deep or wait for the late D | **Seen.** The carrier drifts to a corner and loops | 2 | Every failed rush ends in a clear choice |

### 1.6 The number of rushes

| # | Today | Level | Done when |
|---|---|---|---|
| R26 | **Measured.** About 34 a game come in with an advantage (first table), 13 of them completely alone. A real game has a handful of clean breakaways at most | 1 | About 1 to 4 clean breakaways and 8 to 15 odd-man rushes a game, both teams |
| R27 | **Measured.** Nearly a quarter (23%) of the loosely counted 1-on-0, 2-on-0, 2-on-1 and 3-on-1 entries start within 5 s of the defending team changing, against 12% of other entries | 1 | Bad changes cause a rush now and then, not several a game |

Fewer, but real. Fixing how rushes are played before cutting their number would flood the game with goals, so both have to land together.

---

## 2. Defending the rush

**Perfect:** defenders skate backwards at the attacker's speed, one to two stick lengths away at the blue line, inside shoulder on his outside shoulder. They push him wide and stand up at the line when a forward is coming back. Forwards race back through the middle and pick up the late man.

| # | Today | Level | Done when |
|---|---|---|---|
| D1 | **Measured.** At the blue line, 44% of carriers have no defender closer to the net than they are | 1 | Under 10% |
| D2 | **Measured.** In the middle of the ice nobody is in front of the carrier 28% of the time. When somebody is, he is about 17 ft away | 1 | Somebody in front at least 95% of the time, 6 to 12 ft at the line |
| D3 | **Measured.** Both defencemen are on the right side of the puck only 54% of the time in the neutral zone | 1 | At least 90%, unless one has clearly pinched |
| D4 | **Measured.** Defencemen in front of a rush skate backwards only 22% of the time. They mostly turn and run beside their man | 1 | Backwards by default. They pivot only when beaten wide |
| D5 | **Measured.** After a turnover in the attacking zone, 57% of the time no forward skates back harder than 8 mph over the next 3 s | 1 | At least two forwards near top speed within 1.5 s |
| D6 | **Code.** The first forward goes at the puck and the others take the nearest attacker. Nothing tells them to sprint back, fill the middle lane first or find the late man | 1 | The high attacker has a man on him by the hash marks |
| D7 | **Code.** Nobody says "you take him". Two defenders can chase the same man and nobody switches on a cross | 2 | Crossing attackers are handed over without a gap |
| D8 | **Code.** No standing up at the blue line as a choice based on numbers and help | 2 | It happens with support behind, and never when outnumbered |

---

## 3. Breakouts and leaving the zone

**Perfect:** the first defenceman looks over his shoulder before he gets there. His partner sets up at the net or behind it. The strong-side winger is on the wall at the hash marks. The centre swings low and gives a middle option. The far winger stretches or slashes across. There are always three options, and the forecheck decides which one is used.

| # | Today | Level | Done when |
|---|---|---|---|
| B1 | **Measured.** Pressure makes no difference. 25% are lost with a checker within 8 ft, 26% at 8 to 16 ft and 22% with nobody near | 1 | Clearly different: about 10% lost with time, 30% or more under pressure |
| B2 | **Measured.** 52% leave the zone, or lose the puck, without one pass. A typical exit takes 2.3 s | 1 | Two of three use a pass. Solo exits belong to good skaters |
| B3 | **Measured.** A winger is on the wall only 40% of the time when the puck is deep in their end | 1 | At least 80% on a set breakout |
| B4 | **Code.** Six breakouts exist (up, over, wheel, reverse, stretch, middle). One is picked at the start and kept, even if the forecheck takes it away (`live_hockey.py:567`) | 1 | The defenceman changes his mind when the first option is covered |
| B5 | **Code.** Pass mistakes are partly staged. When the other team is due a shot, the carrier is made to throw the puck to a checker (`live_hockey.py:968`) | 1 | Every giveaway has a visible reason: pressure, a bad angle, a tired or weak passer |
| B6 | **Code.** No shoulder check, no fake, no using the net as a shield | 2 | Good defencemen do it often, weak ones get caught |
| B7 | **Measured.** 10% are cleared or dumped out, rising to 17% when **nobody** is near | 2 | Clears come from pressure, not from free time |
| B8 | **Seen.** The goalie never leaves to stop a rim or set the puck for his defenceman | 2 | Several times a game, more for good puck handlers |
| B9 | **Code.** No set control breakout with everyone swinging together after a change or on the power play | 2 | Seen when the other team sits back |

---

## 4. Neutral zone and entries

**Perfect:** the puck moves north quickly. If the middle is closed, it goes back to a defenceman, over to his partner, and up the other side while forwards swing with speed. At the line there is a choice: carry it, pass it across, chip it past the defender or dump it in.

| # | Today | Level | Done when |
|---|---|---|---|
| N1 | **Measured.** 47% of completed neutral-zone passes go backwards and only 10% gain 20 ft or more. Just 67% are completed | 1 | Backwards only as a real regroup. About 80% completed |
| N2 | **Code.** One fixed three-lane shape every time. No swing, no timing at the line, no overload of one side | 1 | At least four entry looks, picked by coach style and what the defence shows |
| N3 | **Measured.** 47 deep dump-ins a game, and the team that dumps it gets it back only 27% of the time | 2 | About 35 to 40%, with a visible chaser at speed |
| N4 | **Code.** The dump isn't aimed for a fast winger or a weak defenceman | 2 | Hard rim, soft chip and cross-corner dumps are different plays |
| N5 | **Code.** Attackers don't hold up at the line to stay onside. Most offsides come from a random mistimed jump | 1 | Wingers drag a skate or curl at the line. Offsides come from a late pass or poor timing |
| N6 | **Code.** The defending shape hardly changes how entries happen: trap, 1-2-2 and pressure all end the same way | 2 | Against a trap, dump-ins rise by at least a third |

---

## 5. Forecheck

**Perfect:** the first man takes an angle that leaves only one way out. The second reads the pass and jumps on it. The third stays high in the middle. A defenceman pinches only if that third man covers for him.

| # | Today | Level | Done when |
|---|---|---|---|
| F1 | **Code.** The first man skates at the puck, not at an angle that takes a side away | 1 | You can see which way he is forcing the play |
| F2 | **Measured.** It doesn't work: exits succeed as often under pressure as without it (B1) | 1 | A strong forecheck clearly raises lost pucks |
| F3 | **Code.** No link between a pinching D and a forward covering for him | 1 | Every pinch has a cover man, or it is a visible mistake |
| F4 | **Seen.** On retrievals several men follow the puck and leave the middle open | 2 | One man stays high in the slot at all times |
| F5 | **Code.** The forecheck choice moves starting spots but not effort, contact or risk | 2 | A viewer can tell 2-1-2 from the trap within one shift |

---

## 6. Settled attack

**Perfect:** the puck is protected low while the others find soft ice. There is a triangle around the puck, somebody at the net and movement up top. Players trade places. The attack builds until somebody is open, and then the puck goes to the net.

| # | Today | Level | Done when |
|---|---|---|---|
| O1 | **Measured, code.** Open men aren't used. In 15% of settled zone time somebody without the puck stands alone within 30 ft of the net | 1 | He gets the puck or a pass attempt within a second, if there is a lane |
| O2 | **Code.** A player in a good spot is discouraged from staying there. Slot value is cut to about a third when no shot is booked (`live_hockey.py:924`) | 1 | Open in the slot with the puck means a shot |
| O3 | **Measured.** 60% of possessions in the zone last under 4 s, typically 2.7 s | 2 | A clear mix of quick chances and long shifts |
| O4 | **Code.** Seven set plays run on a clock. The phase changes every 3.4 s and the play after 11 s, whatever the defence does | 1 | The next step starts when a man gets open, not when time is up |
| O5 | **Seen.** Players without the puck do small loops around a spot. It looks like floating | 1 | Every man is cutting, screening, supporting or holding a position on purpose |
| O6 | **Measured.** Somebody is at the net in 65% of settled zone time, once an attack has lasted 3 s. Good. Over all zone time it is only about 53 to 57% | 2 | At least 65% overall |
| O7 | **Seen.** Point men mostly stand still and rarely walk the line to change the shooting lane | 2 | Lateral movement before most point shots |
| O8 | **Code.** Net-front men don't fight for position, turn, or look for tips and rebounds on their own | 1 | A visible battle, and tips that change the puck's path |
| O9 | **Code.** No reading of the third forward: he should go high when a D joins | 2 | A D joining never leaves the team with only one man back |

---

## 7. Defending in their own zone

**Perfect:** one man on the puck, one close to help, one in front of the net. The far winger covers the slot and the point at once. The shape moves with the puck and shrinks toward the net. Defenders stay between their man and the goal, sticks on the ice.

| # | Today | Level | Done when |
|---|---|---|---|
| Z1 | **Measured.** No defender is in the slot 27% of the time while the other team is deep | 1 | Under 3% |
| Z2 | **Measured.** Both defencemen are away from the front of the net 43% of the time | 1 | Under 10% |
| Z3 | **Code.** It is pure man to man (`live_hockey.py:656`). Attackers can drag the whole defence anywhere | 1 | Zone, layered and man-to-man are each recognisable from above |
| Z4 | **Measured.** 25% of the time nobody is within 12 ft of the puck carrier in a settled attack | 1 | Only at the point or behind the net |
| Z5 | **Measured.** Covered attackers have about 12 ft of room, and it hardly shrinks near the net | 1 | About 3 to 5 ft in front, 10 to 15 ft at the point |
| Z6 | **Code.** Nobody is told to help low. A 2 on 1 in the corner isn't noticed | 1 | The centre arrives as the second man on low battles |
| Z7 | **Code.** Wingers don't get into the shooting lane as the point man winds up | 2 | Lanes fill before the shot, not after |
| Z8 | **Code.** Box-outs, stick lifts and tie-ups at the net aren't separate actions | 2 | Every net-front rebound has a contest |
| Z9 | **Seen.** After winning the puck, there is no calm first pass or clear shift into the breakout | 2 | Everyone turns to breakout spots within a second |

---

## 8. Passing

**Perfect:** every pass has a reason: beat a checker, change the side, find a better shooter or keep the puck. Hard and flat to the blade, ahead of a moving man. Soft and lifted only over a stick.

| # | Today | Level | Done when |
|---|---|---|---|
| P1 | **Measured.** About 1,300 tried a game: 343 in their own zone, 263 in the middle, 697 in the attacking zone. More than half are in the attacking zone, where the puck should be going to the net | 1 | Under 700 tried, about 550 completed |
| P2 | **Measured.** 27% of completed attacking-zone passes go straight back to the man who just passed | 1 | Under 12%, and only as a give and go or a real point exchange |
| P3 | **Measured.** 45% of completed attacking-zone passes go backwards | 2 | About a third |
| P4 | **Measured.** Players hold the puck for about 1 s, forwards and defencemen alike. Only 7% of forward touches last more than 3 s | 1 | Puck carriers clearly hold it longer than fourth liners and move the defence |
| P5 | **Code.** Misses are partly random error, not mainly pressure, reach, skating speed or a bad stick side | 1 | On replay you can always say why it missed |
| P6 | **Code.** Special passes are on limits: two give and goes and one fake one-timer a game, and trick plays at least 330 s apart (`live_hockey.py:1040`) | 2 | They come from the situation and the player's skill, with no counter |
| P7 | **Code.** No clear look, fake or call for the puck before a pass | 3 | Playmakers look one way and pass the other |

---

## 9. Shooting

**Perfect:** the shot fits the moment. A tap-in, a one-timer off a cross-ice pass, a quick release in traffic, a wrist shot through a screen, a slap shot with time. The angle decides the target, and bad-angle shots are taken on purpose, for a rebound.

| # | Today | Level | Done when |
|---|---|---|---|
| S1 | **Code.** Shooting isn't a choice (cause 1 above). Players pass up clear looks, then shoot because the clock says so. Snipers even have a "shoot more" setting (`live_skills.py:42`), but nothing reads it | 1 | A player shoots when the look is better than the next pass, and holds when it isn't |
| S2 | **Code.** The spot is picked at random inside an area, then the shot type is drawn from a weighted list by chance type and skill (`live_hockey.py:1130`, `1951`) | 1 | Type follows from pass direction, hand, pressure and distance |
| S3 | **Measured.** Everything comes from the middle. 72% of shots are within 30° of straight on, and only 6% from sharper than 60° | 2 | More from the outside and the goal line. Compare with a public NHL shot map |
| S4 | **Measured.** 32% of attempts come from 45 ft or more | 2 | Compare with the same shot map. Long shots need a screen or a rebound plan |
| S5 | **Code.** Goals cross the line at a random height and width that ignore the angle and the open side (`live_hockey.py:1851`) | 1 | Goals go where the goalie isn't |
| S6 | **Code.** Saved shots are aimed at the goalie's body | 1 | Pads, glove, blocker, post and chest saves, each from the shot's real target |
| S7 | **Measured.** 29% of attempts are blocked. In 53% of those nobody was within 3 ft of the lane when the puck left, so a defender has to get there after the release | 1 | Blocker already in the lane or clearly sliding into it |
| S8 | **Measured.** Only 49% of shots tagged "screened" have a teammate at the net | 1 | 100%, or no tag |
| S9 | **Measured.** 19% of attempts miss the net. The match engine sets that number | 3 | About 22 to 28% |
| S10 | **Measured, good.** One-timers look right: 100% follow a pass, are released at once, and are taken nearly standing still | – | Keep |
| S11 | **Code.** Few signatures: a star's favourite spot, release and side aren't followed play after play | 2 | With tags off, you can recognise a top scorer by where and how he shoots |

---

## 10. Goalies

**Perfect:** out against the shooter, deeper as the pass threat grows, on the post when the puck is low. He tracks, pushes, sets, then saves. Goals come from a reason: a screen, a pass he was late on, a tip, a perfect shot or a mistake.

| # | Today | Level | Done when |
|---|---|---|---|
| G1 | **Measured.** He is never caught. He was more than 2 ft off the shot line on 1% of shots and on **none of the 55 goals**, though a third of shots come after a pass of more than 25 ft across | 1 | On cross-ice goals he is visibly late |
| G2 | **Measured.** So goals go through a goalie standing in the right place. It feels like luck | 1 | In 20 random goals a viewer can say why each went in |
| G3 | **Measured.** Depth is typically 4 to 5.5 ft wherever the puck is | 2 | Clear difference between a rush, a point shot and a puck behind the net |
| G4 | **Measured.** He essentially never leaves the crease in nine games | 2 | Plays rims, races for loose pucks and goes to the bench properly |
| G5 | **Code.** Hands and legs don't react to the real target. The pose is picked by shot height | 2 | Glove, blocker, pad and stick saves match where the puck went |
| G6 | **Code.** Goalies all play alike apart from small speed and reading differences | 3 | Aggressive and deep goalies are easy to tell apart |

---

## 11. Rebounds, loose pucks and battles

**Perfect:** a save starts the next play. The puck goes where the save sent it, sticks jab at it, somebody ties up a man, and there is a second and third shot within two seconds.

| # | Today | Level | Done when |
|---|---|---|---|
| L1 | **Measured.** After 505 saves there was **no** second shot within 3 s. Not once | 1 | About one save in ten gives a quick second try |
| L2 | **Measured.** Shots labelled "rebound" come a typical 25 s after the last shot | 1 | The label means a shot within 3 s of a save, block or post |
| L3 | **Code.** Rebound direction is random instead of following the save | 1 | Low pad saves kick out to the side. Chest saves drop or get covered |
| L4 | **Measured.** A loose puck has nobody within 25 ft for 7.5 to 9.3% of play (five-game count, see the other file) | 1 | Under 1% |
| L5 | **Code.** Wall battles are a short timer with a winner, 0.6 to 1.7 s | 2 | Pinning, spinning off, kicking it free and a second man arriving |
| L6 | **Code.** Hits happen when closing speed is high enough. They aren't used to finish a check or separate a man from the puck on purpose | 2 | Physical players hunt them, and a hit usually changes possession |
| L7 | **Measured.** 17 of 20 penalties came with no opponent within 8 ft (three-game count) | 1 | Every penalty has a visible foul on a real opponent |

L1 needs the match engine to allow quick second shots. The earlier review left that open on purpose, because it changes scoring everywhere. That is now decided: one booked chance may hold two or three shots (see the build order).

---

## 12. Skating and movement

**Perfect:** weight. Players build speed with crossovers, glide into turns, stop hard, pivot from backwards to forwards and lean. You can tell a tired man from a fresh one.

| # | Today | Level | Done when |
|---|---|---|---|
| M1 | **Measured, good.** Top speeds are believable, typically 21 mph with a range of 19 to 23 | – | Keep |
| M2 | **Code.** No crossovers, pivots or edges. Turning is the same smooth curve for all | 2 | Quick skaters cut inside heavy ones |
| M3 | **Measured.** Only about 6% of movement is backwards | 1 | Defencemen facing a rush go backwards at least 70% of the time |
| M4 | **Code.** Players never settle. Near a spot they keep making small loops (`live_hockey.py:701`) | 1 | They stop, set their feet and read the play |
| M5 | **Seen.** Attacker and checker skate side by side on the same curve for seconds, like a pair on a string | 1 | Checkers cut the angle, lose a step on a fake and recover |
| M6 | **Code.** There is a reaction delay, but reading the play early or being fooled isn't visible | 2 | Smart players arrive first without being faster |
| M7 | **Seen.** Tired players don't look tired | 3 | Slower return, longer glide, late to loose pucks |

---

## 13. Line changes

**Perfect:** forwards change after the puck goes deep, one or two at a time, the man nearest the bench first. Defencemen go when the puck is deep and a forward covers. Nobody leaves when the other team is coming. When a team does get caught, you see it and it costs them. In the second period the bench is far away, and tired men get trapped.

| # | Today | Level | Done when |
|---|---|---|---|
| X1 | **Measured, seen.** Men leave while the other team is attacking. About 123 a game step off when the other team last had the puck past centre, 55 of them defencemen | 1 | Close to zero, except as a visible mistake |
| X2 | **Measured.** 18% of all players changing on the fly leave with the puck in their own zone and the other team last on it | 1 | Under 1% |
| X3 | **Code.** After 9 seconds of waiting, the change goes ahead whatever is happening (`live_motion.py:2135`) | 1 | The wait only ends when it is safe, or when the coach forces it |
| X4 | **Measured.** 73% of all changes are on the fly, about 566 men a game | 2 | Compare with a real game count. Fewer, in waves you can follow |
| X5 | **Measured.** Typical shift is 41 s, which is good, but 15% last under 20 s and 16% over 60 s | 2 | Under 5% each, special teams apart |
| X6 | **Code.** Changes are built around who the engine needs for the next shot, not around tired legs or matchups | 1 | Lines stay together, roll in order, and break only for a reason the viewer can see |
| X7 | **Measured.** At even strength, about 40 s a game are played with a team short a man because of a change | 2 | Under 15 s, and never in their own zone |
| X8 | **Code.** Both benches sit on the same side as they should, but the long second-period change doesn't change anyone's decisions | 2 | More trapped shifts in the second period than the first |
| X9 | **Code.** No defence-first or forwards-first timing based on the play, no trapped line icing the puck to get off | 2 | A tired line under pressure gets it out, or ices it |

---

## 14. Faceoffs

| # | Perfect | Today | Level | Done when |
|---|---|---|---|---|
| C1 | Most wins are drawn back to a defenceman or a waiting winger | **Measured.** A centre is the first man to touch it 81% of the time | 1 | A clear win goes back to a teammate in at least 70% |
| C2 | Lost and tied draws are fights for the puck | **Measured.** The winner's team touches it first 96% of the time | 2 | Some wins are messy and wingers decide them |
| C3 | Attacking-zone draws have set plays: quick shot, tip at the net, point one-timer | **Code.** The next booked shot decides, not a called play | 2 | Three or four plays, picked by coach and handedness |
| C4 | Defending wingers sprint to the points, and centres tie up | **Code.** After the drop everyone goes to normal jobs | 2 | You can see it on every defensive-zone draw |

---

## 15. Special teams and other strengths

### Power play

**Perfect:** controlled entry with a drop pass, set up within about 10 s, five men in clear jobs. The puck moves faster than the box can, until a shooter has a lane. Every dead puck is hunted.

| # | Today | Level | Done when |
|---|---|---|---|
| T1 | **Measured.** 3 goals from about 52 penalties. The chances were worth about 10, so part of this is bad luck in a small sample | 1 | About 20% over 100 games |
| T2 | **Measured.** The puck is held in the attacking zone for 43% of power-play time | 1 | About 55 to 60% |
| T3 | **Measured.** All five spots of the 1-3-1 are filled together only 20% of the time. Other shapes are used too, so this is a guide | 2 | The chosen shape is readable from above in most set-up time |
| T4 | **Code.** No drop-pass entry and no one-touch passing to tire the box | 2 | Both visible every game |
| T5 | **Seen.** The puck is carried around the outside with one checker following | 2 | The puck moves by pass, and the box has to shift |

### Penalty kill

| # | Perfect | Today | Level | Done when |
|---|---|---|---|---|
| T6 | Tight box or diamond, sticks in lanes. Pressure on bad touches and backs turned | **Measured, code.** Shapes exist. On average 2.4 of 4 are near the slot, and there is no trigger to jump | 2 | A bobbled puck brings pressure at once |
| T7 | Clears go the full length, then the men change | **Code.** Clears exist but the change isn't tied to them | 2 | Most changes follow a clear |
| T8 | Short-handed rushes are real, or a smart puck kill | **Code.** Only from booked shots | 3 | A few chances a week, by the right players |

### 4 on 4, 3 on 3, empty net

| # | Perfect | Today | Level | Done when |
|---|---|---|---|---|
| T9 | 3 on 3: long possession, circling back, then sudden 2 on 1s both ways | **Measured, seen.** Somebody has the puck only 60% of the time and there are few clear rushes. 14 shots and no goals in 5 minutes of sample | 1 | At least 80% possession, several clear rushes per overtime |
| T10 | 4 on 4: defencemen join, more room | **Code.** Same habits with fewer men | 2 | Visibly more open than 5 on 5 |
| T11 | 6 on 5: the extra man at the net or half wall, point shots through traffic. Defenders block, clear and aim for the empty net | **Code.** Own shape for the extra attacker is missing. Few games had it, so it isn't measured | 2 | The last two minutes look desperate |

---

## 16. Reading the game: score, time, style

| # | Perfect | Today | Level | Done when |
|---|---|---|---|---|
| V1 | Leading late: safe chips, one man in, short shifts. Trailing: pinches, more risk, more shots | **Code.** An urgency number moves pace and risk a little, but habits stay the same | 2 | With the score hidden, a viewer can guess who is behind in the last 5 minutes |
| V2 | A play is worth more after a big hit, save or penalty kill | **Code.** Momentum is a small number | 3 | Visible in pace for the next minute |
| V3 | Player types make different choices: speedsters go wide, power forwards drive, playmakers hold, grinders chip and hit | **Code.** Player types exist and nudge the choices. **Measured:** hold times look the same for forwards and defencemen | 1 | Each type is recognisable within three shifts with tags off |
| V4 | Good teams look better: cleaner exits, more support, faster reads | **Not measured** | 2 | Best against worst team: clearly different exit and entry success |
| V5 | Coach orders change the hockey, not just the numbers | **Code.** They move starting spots (see F5, N6) | 1 | A viewer can name the order from the play alone |

---

## "Done" items from the last review that aren't done yet

[LIVE_GAMEPLAY_FIX_PLAN.md](LIVE_GAMEPLAY_FIX_PLAN.md) marks these as done. The feature is there. The play isn't.

| Item there | Says | What nine games show |
|---|---|---|
| R5 rush label | "Breakaway" only when the skater is truly alone | 55% have a defender in front (R4) |
| R13, C3 goalies | The goalie has to travel | He travels, but always arrives on time (G1) |
| R6 screened shots | A real forward stands in front | Only 49% (S8) |
| E2 breakouts | Six breakouts | They exist, but pressure and options don't matter (B1, B4) |
| Backward skating | Players skate backwards | Rarely when it counts: 22% against a rush (D4) |

---

## Build order

Each step is playable on its own, and each makes the next one easier.

| Step | What | Items |
|---|---|---|
| 1 | **Count the numbers.** One shared answer, ten times a second: how many attackers, how many defenders, who is beaten, who is open | Needed by 1, 2, 7, 13 |
| 2 | **Defend properly.** Gap, backwards skating, backcheck through the middle, safe line changes. This cuts the false breakaways | D1 to D8, X1 to X4, R26, R27 |
| 3 | **Play the rush.** Jobs for 1 on 0, 2 on 0, 2 on 1, 3 on 1, 3 on 2, for attackers, defenders and goalie | R1 to R25 |
| 4 | **Let players shoot.** Shooting becomes a choice, and the booked shot follows the play | S1 to S8, O1, O2, P1 |
| 5 | **Goals with a reason.** Goalies can be late, goals go to the open side, rebounds bring second shots | G1 to G6, L1 to L3, S5, S6 |
| 6 | **Own zone and breakouts.** Coverage with layers, breakouts that react to the forecheck | Z1 to Z9, B1 to B9, F1 to F5 |
| 7 | **Settled attack, entries, passing.** Plays move on when a man is open | O3 to O9, N1 to N6, P2 to P7 |
| 8 | **Special teams, faceoffs, battles** | T1 to T11, C1 to C4, L4 to L7, X5 to X9 |
| 9 | **Style and polish** | M1 to M7, V1 to V5, S9 to S11 |

### Decided: booked shots, better moment

Chosen 24 Dec 2026. Steps 4 and 5 follow these rules:

- The match engine still decides roughly how many chances and goals there are, so season scoring stays about the same.
- The live game picks **when** and **who**, from the best look that really appears.
- One booked chance may hold two or three quick shots, so rebounds can happen.
- **Check before it ships:** goals, shots and win rates over 200 live games match 200 simulated ones.

Not chosen: letting the play decide everything. Live and simulated games could drift apart, and all scoring would need balancing again.

## The final test

Watch 20 random rushes, 20 breakouts, 20 goals and 20 line changes from above, with names hidden. Somebody who knows hockey says what each player was trying to do. **Perfect is when they can answer for at least 18 of 20 in every group, and never say "why did he do that?"**

## Not checked

- How strongly player types and team quality show in play (V3, V4), beyond the figures given
- 6 on 5 and 5 on 3, because too few came up
- Official NHL figures for rushes, entries and passes. I couldn't find them publicly, so those targets are estimates
- The odd-man counts depend on where I draw the line. "In the play" means within 8 ft of the carrier or closer to the net. A stricter or looser line moves the counts, but the pattern held with both definitions I tried
- A possession counts as a rush from the moment the puck is carried over the blue line. Rushes that began and died before the line aren't included

Where the game stands against this standard after the bigger-ice round is in [the recording errors list](LIVE_GAME_ERRORS_FROM_RECORDING_2026-12-24.md), last section.
