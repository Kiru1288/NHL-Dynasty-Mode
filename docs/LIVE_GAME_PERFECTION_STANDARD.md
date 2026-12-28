# Live game: the perfection standard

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

**Not done, or not good enough yet**

- Who takes a shot is still the engine's choice, not the live play's.
- Defencemen skate backwards too little, and some forwards are slow to come back.
- Power plays spend too little time set up in the zone. Some passes and shots still look forced.
- No screen to pick shooters when a shootout starts. The order is set beforehand on the coach board.
- Penalty shots, coach's challenges, club goal songs and an arena announcer do not exist.
- After losing out in a live playoff game, the bracket's elimination pop-up does not show.

**Not checked**

- Outdoor games in the live rink.
- A forced failed save at the final horn.
- One whole game watched start to finish at normal speed.
- Every single item number below. Only the areas listed above were checked.

24 Dec 2026. Written as a review, before the fixes.
This replaces `LIVE_GAME_ISSUES_2026-12-24.md`; everything in that list is included here.

## What perfect means

> You sit down to watch your team. You know the players without reading a tag. You always know the score, the time, who has the puck and why play stopped. What you see, hear and read is always the same story. When you give an order, you see it happen. When it ends, the result is saved and it is yours, win or lose.

Six rules decide every argument:

1. **One truth.** The picture, clock, caption, stats and result never disagree.
2. **Nothing important is skipped.** Every goal, penalty, whistle and faceoff that matters is shown, with its reason.
3. **It is your team.** Your numbers, your jersey, your logo, your building.
4. **It is hockey.** The rules are the same every time, and shots grow out of the play.
5. **You are the coach.** Every order has a visible effect, and no control is for show.
6. **No undo.** Once the puck drops, the game counts.

## How to read this

- **Seen**: watched on screen, in your clip or in my test games
- **Measured**: counted over full test games
- **Code**: read in the code, not watched
- **Level 1** breaks trust or the game. **Level 2** makes it look unfinished. **Level 3** is polish.
- **Done when** is a test somebody can run. If it can't be passed, the item isn't done.

## The ten that matter most

| # | Problem | Item |
|---|---|---|
| 1 | When a period ends you stare at an empty rink for about a minute | F1 |
| 2 | Leave a game, start it again, and the same game replays goal for goal. You can throw away any loss | L1, L2 |
| 3 | The shootout winner is picked before anyone shoots, so your shooter order can't change it | K4 |
| 4 | You can't watch a playoff game live | K1 |
| 5 | Jersey numbers are made up | A1 |
| 6 | No logos, no custom jerseys, no custom arena | A3 to A6 |
| 7 | 17 of 20 penalties were called with no opponent within 8 ft of the guilty player | B6 |
| 8 | The game skips the whistle, the foul and the faceoff, then drops you into a new play | E1 to E3 |
| 9 | Captions describe plays that aren't happening | H1 |
| 10 | On a phone turned sideways, the rink is a thin strip about 20 pixels tall | N1 |

---

## A. Identity: it is your team

| # | Perfect | Today | Level | Done when |
|---|---|---|---|---|
| A1 | Every real player wears their real number | **Seen.** Eichel is 13 (9), Marner 78 (93), Stützle 62 (18), Sanderson 74 (85), Theodore 6 (27), Ullmark 40 (35). The import saves `sweater_number`; the live game reads `jersey_number`, finds nothing and invents one (`real_nhl_roster_importer.py:2075`, `sweater_numbers.py`). 351 of 821 players have a real number on file; none reach the ice | 1 | All 351 match on the ice, scoresheet, captions and final screen. Nobody on a team shares a number or wears a retired one |
| A2 | A number never changes unless you change it | **Code.** An invented number has no story behind it | 2 | The same player keeps the same number across a full season and a reload |
| A3 | The team logo is on the scoreboard, centre ice, pregame, goal card, period card and final | **Seen.** Three-letter codes everywhere. No logo appears once | 1 | A screenshot of each of those six places shows both logos |
| A4 | Both teams wear the exact jersey from Franchise Identity: stripes, shoulders, sleeves, number colour and crest | **Code, seen.** The live game receives only a few colours (`_team_card`, `player_tracking_sim.py`) | 1 | Your jersey design and a skater on the ice, side by side, are clearly the same jersey |
| A5 | Every club is in its right colours, home and away | **Measured.** Anaheim comes out brown, Seattle's home jersey red, Vegas grey with no gold. All away teams are plain white with one trim colour | 1 | A sheet of all 32 clubs, home and away, with none wrong |
| A6 | Your arena is the arena: name, seat colours, ice tint, centre ice, banners, lights, scoreboard | **Code, seen.** None of it is read. Every building is the same (`pixelRink.js`) | 1 | Change any one arena setting and the next live game shows it |
| A7 | Third jerseys, outdoor games and special nights look special | **Code.** The live game has no handling for outdoor games at all | 2 | An outdoor game is played outdoors, in the outdoor jerseys |
| A8 | The captain and alternates wear the C and A | **Code.** Not passed to the live game | 3 | The letters are on the jersey or the name tag |
| A9 | Retired numbers hang as proper banners with a name | **Seen.** A pill reading "#87" floats over the crowd all game with nothing to say what it is (`SimTracker.js:4374`) | 2 | A first-time viewer can tell what it is |

## B. Rules and whistles

| # | Perfect | Today | Level | Done when |
|---|---|---|---|---|
| B1 | The same play always gets the same call | **Code.** Offside, icing and goalie freezes are only called if the next planned shot is more than 11 s away (`live_hockey.py:1496`) | 1 | No rule looks at the shot script. Every missed call in ten games is zero |
| B2 | Every offside is called | **Measured, approximate.** About 19 carried entries had a man clearly over the line first and no whistle, against 28 that were called, in three games. Dump-ins are never checked | 1 | The offside checker finds no missed entries in ten games |
| B3 | Delayed offside and tagging up exist | **Code.** Players hold back at the line, but a man caught offside is whistled at once or ignored. There is no "arm up, play on" | 2 | An early man skates back out and play goes on |
| B4 | Every icing is called, with a race to the dot | **Measured, approximate.** About 20 icings missed against 26 called, in three games | 1 | None missed in ten games |
| B5 | "Out of play" means you saw the puck leave | **Seen.** Shots at the goalie or just wide are followed by "Out of play" while the puck stays in | 1 | Every such whistle has the puck crossing the glass on screen first |
| B6 | You see the foul before the penalty | **Measured.** In 17 of 20 penalties, no opponent was within 8 ft of the guilty player in the last 1.5 s. The offence name is chosen afterwards (`_infraction`, `player_tracking_sim.py`) | 1 | Each penalty shows two players in contact, and the act matches the name |
| B7 | A sensible mix of fouls | **Measured.** 7 of 20 were high-sticking, 4 of them doubles | 3 | The mix over 50 games is close to a real season |
| B8 | Delayed penalty: arm up, goalie leaves, play goes on until a touch | **Code.** There is a caption and a small tag for it, but no referee and no arm | 2 | You can tell a call is coming without reading |
| B9 | Fights, matching minors, misconducts, penalty shots and coach's challenges happen now and then | **Code.** No code for them was found in the live game. Fighting exists only as a word | 3 | Each appears at a believable rate, or is deliberately ruled out |
| B10 | Injuries happen on the play that caused them | **Code.** No in-game injury was found in the live game | 2 | A player hurt in the result is seen getting hurt and leaving |
| B11 | Tactics affect how many penalties you take, and you can feel it | Not checked | 3 | An aggressive plan takes measurably more penalties over 50 games |

## C. The hockey

Measured over two standard test games and three games with real rosters. NHL figures are approximate.

This is the short version. Every situation (rushes, breakouts, coverage, shooting, line changes and more) is in [LIVE_GAMEPLAY_PERFECTION_STANDARD.md](LIVE_GAMEPLAY_PERFECTION_STANDARD.md).

| # | Perfect | Today | Level | Done when |
|---|---|---|---|---|
| C1 | Passes have a purpose. About 400 to 480 are completed a game, both teams | **Measured.** 1,385 and 1,351 tried, roughly 1,000 completed. More than twice too many | 1 | Under 550 completed, and each one gains ice, beats a checker or keeps the puck |
| C2 | Pass completion looks like the pros | **Measured.** 73 to 76% | 2 | About 80% or better at even strength |
| C3 | Somebody is always going for a loose puck | **Measured.** For 7.5 to 9.3% of play nobody is within 25 ft of a loose puck. It sits alone for 2.5 s or more about 14 times a period | 1 | Under 1% of play, and never longer than 1.5 s |
| C4 | The puck slides like a puck on ice with boards | **Measured, seen.** About 8 slides of 80 ft or more a period (17:46 to 17:41 in your clip) | 1 | Long slides only from a clear, a dump-in or a rim |
| C5 | Shots grow out of the play | **Seen, code.** Shots are decided first and the play is filled in around them, so the setup and shot don't connect | 1 | In 20 random goals, a viewer can explain how each one happened |
| C6 | Players keep their spacing | **Measured, seen.** Opponents overlap for about 97 s a game and teammates for about 27 s. Clumps of three to six are common in front of the net | 1 | Teammates never share a spot. Opponents overlap only in a battle or a check |
| C7 | Someone is in front of the net when the team is on the attack | **Measured.** 53 to 57% of zone time | 2 | At least 65% |
| C8 | Stars look like stars | **Seen.** Skaters all move the same way, so you need the tag to know who it is | 2 | With tags off, you can pick out the fastest and most skilled man on the ice |
| C9 | Missed shots are a normal part of the game | **Measured.** 61 of 347 attempts missed the net (18%). About a quarter is normal | 3 | 22 to 28% over 20 games |
| C10 | The goalie moves with the play: out to challenge, back on the rush, post to post | **Measured.** He stands 5 ft out and is within 5.6 ft 95% of the time. He hardly ever plays the depth | 2 | His depth changes with the angle and the distance |
| C11 | Assists go to the men who made the play | **Measured.** 8 of 29 went to a player who hadn't touched the puck on that possession. One goal was "unassisted" after a clear pass | 1 | The last two teammates to touch it get the assists, every time |
| C12 | 3 on 3 is wide open: long possession, odd-man rushes | **Seen.** It plays, but slowly, with long quiet spells around the outside | 2 | Several clear rushes in an average overtime |
| C13 | The live game and "Just the result" are equally fair | **Code.** The live game ignores tired teams on back-to-back days (`home_b2b=False`, `player_tracking_sim.py:5275`, `6509`) | 1 | 200 games each way give the same win rate |

## D. Players, sticks and puck

| # | Perfect | Today | Level | Done when |
|---|---|---|---|---|
| D1 | You can see who shoots left and who shoots right | **Seen.** Side-on, both sticks are drawn in almost the same place. The hand on file is right, the drawing isn't | 1 | Shown ten still pictures, a viewer gets ten right |
| D2 | Hands never swap | **Seen, redrawn.** Skating backward or poke checking, the arms cross and the wrong hand is on the stick | 1 | Every pose, direction and hand on one sheet, none wrong |
| D3 | The stick is always whole | **Seen, redrawn.** It breaks up when he faces you and vanishes when he faces away | 1 | The stick is visible in every direction |
| D4 | Goalies look like goalies: big pads, mask, blocker, trapper | **Seen.** They read as skaters with a slightly different shape | 2 | You can spot the goalie instantly in the smallest view |
| D5 | Goalies catch with the correct hand | **Code.** All of them catch left (`goalieSkeleton`, `pixelSkaters.js`) | 2 | Right-catching goalies are mirrored |
| D6 | Players look like themselves | **Code.** Everyone has one skin colour (`makeKit`). The headshots already know better | 2 | The skin tone matches the headshot |
| D7 | Different bodies are obvious | **Code, seen.** There are three builds, but they are hard to tell apart | 3 | A 6'7" defenceman towers over a 5'9" winger |
| D8 | You never lose the puck | **Seen.** It is a small black dot that disappears in a crowd and at the boards | 1 | A viewer can point to it in 20 out of 20 stills |
| D9 | Moves have a shape: slap shot, one-timer, deke, dive, celebration, fall | **Seen.** Most plays look like the same skating pose | 2 | Each move can be named with the sound and captions off |

## E. Skips and flow

| # | Perfect | Today | Level | Done when |
|---|---|---|---|---|
| E1 | A skip happens only at a whistle or a true dead spell | **Seen.** 8 skips in your 110 s hid 173 of 270 game seconds. In my game, 11 skips in 172 s hid 543 s. They land mid-play, even on a power play (`liveReel.js`) | 1 | No skip while the puck is live in an attacking zone or during special teams |
| E2 | The cause of every whistle is on screen | **Seen.** Penalties cut from normal play to players already lined up | 1 | In ten games, every whistle has its cause shown |
| E3 | Whistle, then faceoff, then play | **Seen.** Faceoffs after a whistle are skipped, so a stoppage is followed by an unrelated play | 1 | Every whistle you see is followed by its faceoff |
| E4 | A skip tells you what you missed | **Seen.** Purple stripes cover the rink with only a clock time | 2 | One line, such as "2 minutes later: no shots, Ottawa in control" |
| E5 | You choose the pace in plain words | **Seen.** Five speeds and three modes, with a small "Broadcast cut" menu. New users get the most confusing mode by default | 2 | A first-time user picks the mode they want without help |

## F. Presentation: start, breaks and finish

| # | Perfect | Today | Level | Done when |
|---|---|---|---|---|
| F1 | The horn sounds, the period card comes up at once | **Seen, measured.** After the 3rd period of a tied game, I sat through about 65 seconds of empty ice. The clock already read OT 5:00, "3 on 3" was showing, and an old caption stayed up. Then the card came. It happened again before the shootout, for about 55 s. The game builds a 60 s empty break into every intermission in all three measured games, though I didn't time the first two on screen | 1 | The card is up within 2 s of the horn, every period |
| F2 | "Drop the puck" works once and play starts | **Seen.** Before overtime the card went away, then came straight back on top of live play, and had to be pressed again | 1 | One press, one start, 20 out of 20 |
| F3 | The break has the right name | **Seen.** The break before overtime is called "3rd intermission" and its clock reads 0:01 | 2 | It says "Overtime next" |
| F4 | A real pregame show: building, crowd, records, form, goalies, starting lines, one story, one key matchup, anthem, warm-up | **Seen.** One card with two team codes and one goalie. It closes itself after about 9 s | 1 | About 45 s, skippable at any time, all facts true |
| F5 | The opening faceoff feels like an event | **Seen.** Players straggle from the bench while a line of text says they're lining up | 2 | Introductions, lights, set, drop |
| F6 | Intermission is useful: score, shots, chances, best players, what to fix | **Seen.** Small goals and shots, one play written like a log entry, and stars. "Check your lines and tactics" has no button to do either | 2 | Two clear buttons, "Change plan" and "Next period" |
| F7 | First star looks like the best star | **Seen.** First star shows one star and third star shows three, so third looks best | 2 | 1st, 2nd and 3rd are written out |
| F8 | The final tells the story: goals by period, scorers, goalies, turning point, what it means in the standings | **Seen.** Score, stars and a stat table. No goals are listed, and nothing about the standings | 1 | You can tell someone how the game went from that screen alone |
| F9 | The final stands alone | **Seen.** The Game panel stays open behind it, and leftover tags such as "Opening faceoff" and "Slashing" sit on top | 2 | Nothing else on screen |
| F10 | A win feels like a win and a loss like a loss | **Seen.** The two look the same | 2 | You can tell the result with the text blurred |

## G. Goals, penalties and officials

| # | Perfect | Today | Level | Done when |
|---|---|---|---|---|
| G1 | You see the puck go in | **Seen.** Never clearly, live or on the replay | 1 | The puck crosses the line, the net moves, the light goes on |
| G2 | The team celebrates together | **Seen.** Sticks go up where they stand, for about 1 s. Nobody goes to the scorer | 1 | 5 s or more, players meet, then skate past the bench |
| G3 | The replay shows the goal from a better angle | **Seen.** Same camera, and it starts about 6 s early in the neutral zone. It lasts about 12 s | 2 | 6 s or less, closer, with the scorer and the puck marked |
| G4 | A goal against you isn't cheered | **Seen.** Same "GOAL!" card for both teams | 1 | Your goal is a party. Theirs is short and quiet |
| G5 | The replay talk matches the replay | **Seen.** "Nobody catches him", with three defenders around him. It also praises a pass the scoresheet doesn't credit | 1 | It is written from what is on screen |
| G6 | Referees and linesmen are on the ice | **Seen, code.** None exist, yet a caption says "the linesman's arm goes up" | 1 | Two of each, in the right places, out of the way |
| G7 | They do the job: drop the puck, raise the arm, signal the call, wave off, escort | **Code.** Nothing | 1 | You can name the call with sound and text off |
| G8 | A whistle stops everything | **Seen, code.** One quiet half-second beep, a small tag, and players drift (`SimTracker.js:1022`) | 1 | Loud whistle, players react, and the reason is large on screen within half a second |
| G9 | A penalty says who, what, how long and what it means | **Seen.** A tiny "Penalty" tag. The reason only shows after the next faceoff | 1 | A clear card before the faceoff: name, face, call, minutes, "Vegas power play" |
| G10 | The penalised player skates to the box and sits | **Seen.** He turns into a head on the glass | 2 | The walk, the door, the seat, the release |
| G11 | Players line up properly for a faceoff | **Seen.** Before the penalty draw, three Ottawa men stood in a column on the dot. By the drop, they were on the right side in all 212 measured faceoffs | 2 | They glide to their spots with no stacking |

## H. Booth and captions

Measured over three full games, about 420 captions each.

| # | Perfect | Today | Level | Done when |
|---|---|---|---|---|
| H1 | Every line is true at the moment you read it | **Measured, approximate.** "Behind the net" was wrong 16 times in 29. "Along the boards" was wrong 35 in 46. "Holds on" was said 15 times in 63 with no whistle after it. "Nobody with him" had a defender within 8 ft 5 times in 11 | 1 | A checker compares each line with the ice and finds under 1% wrong |
| H2 | Lines leave when they stop being true | **Seen.** "Yakemchuk has it behind the net" stayed up 11.7 s while the other team had the puck | 1 | Any play line is gone within 1 s of the puck changing hands |
| H3 | The big moment beats the story | **Seen.** Season stats and jokes run through tied overtime. A chat about a side bet ran for over 20 s, through a whistle and into live play | 1 | No stories in overtime, the last 2 minutes, or on a power play |
| H4 | The booth lives in the hockey world | **Seen.** "An 86 overall", "rating is up 5" | 1 | No ratings, ever |
| H5 | Every line has a point | **Seen.** "Is that right?", "That's the truth.", "Paces are paces", "Let me throw a projection at you." | 2 | Remove any line that teaches nothing and answers nothing |
| H6 | It doesn't repeat itself | **Measured.** 48 to 62 exact repeats a game. One save line came up 9 times | 2 | No line twice in a game |
| H7 | No typos | **Measured.** "with the the give-and-go" in all three games (`live_calls.py:80`) | 2 | None in 100 games |
| H8 | The goal call is the best line of the night | **Seen.** It reads like the rest | 2 | Special calls for winners, hat tricks, milestones and firsts |

## I. Sound

| # | Perfect | Today | Level | Done when |
|---|---|---|---|---|
| I1 | A natural voice, or a well-made silent mode | **Seen.** Flat computer voices, or a paid option described in technical words | 2 | One switch: "Commentary on / off", and it sounds good by default |
| I2 | The crowd follows the puck: rising on a rush, "ooh" on a near miss, a roar on a goal, silence on a goal against | **Code.** A steady hum that changes with the mood. No "ooh" was found | 1 | With your eyes closed you know when a chance happened |
| I3 | Your club has its own goal horn and song | **Code.** One made-up horn for all clubs. Away goals get a whistle | 2 | Two clubs, two horns |
| I4 | Skates, sticks, posts, boards and glass sound real | **Code.** Every sound is generated, not recorded | 2 | A listener can name each sound |
| I5 | The building has a voice: announcer, organ, music in breaks | **Code.** An organ now and then. No announcer | 2 | Goals and penalties are announced |
| I6 | Simple sound settings | **Seen.** The controls spill out of their box, and the words are technical | 2 | Voice, crowd, effects: three sliders, inside the box |

## J. Coaching

| # | Perfect | Today | Level | Done when |
|---|---|---|---|---|
| J1 | One bench screen holds everything | **Seen.** Five tabs, two buttons, a bell and a side strip | 1 | Any order in two taps, with the plan always visible |
| J2 | Coaching never makes you miss play | **Seen.** Panels cover more than half the ice while the game keeps running | 1 | The rink stays whole, or the game waits |
| J3 | You see the order happen | **Seen, code.** You get "Sent to the bench", then it starts at the next whistle or change, with little to show it did | 1 | "Aggressive forecheck: on now", then what it changed |
| J4 | Real power play and penalty kill units, with players in positions | **Seen, code.** Two switches with two choices each, on a mostly empty bar. Unit orders are refused (`player_tracking_sim.py:4679`) | 1 | Pick five men and a shape for each unit, and see them on the ice |
| J5 | The current setting is always lit | **Seen, code.** The plan starts "balanced", which isn't one of the special teams buttons, so none is lit | 1 | Exactly one choice is lit in every group |
| J6 | Change lines during the game, with names, positions, energy and hand | **Seen.** You can send a line, sit a player, or shake things up. You can't move a man. Clicking "L1" sends the line, but nothing says so | 1 | Drag a player to a new line and he plays there next shift |
| J7 | Change the goalie | **Measured.** The game answers "Unknown order" to a goalie change, and there is no button | 1 | Pull your starter and the backup skates in |
| J8 | Pulling the goalie is protected | **Code, measured.** The button needs a second press within 4 s, but doesn't say what you're risking. The game allowed it at 15:01 of the 1st period at 0-0, and the next goal went into the empty net | 3 | Outside the last minutes, it warns you in plain words |
| J9 | Match lines against theirs | No control found | 3 | "Keep Pinto on Eichel" works at home |
| J10 | Plain words | **Seen.** "Blender", "Undo blender", "CF-CA", "xGF" | 2 | A new fan understands every label |
| J11 | Stats answer a question | **Seen.** A wide table cut off at the edge, with a long note about estimates | 2 | Who is playing well, who is tired, who is winning the matchups |
| J12 | Advice worth taking | **Seen.** The assistant suggests things in a small side box, late | 2 | One suggestion at a time, with a reason and a yes button |
| J13 | Help fits on one screen | **Seen.** Four columns of text that scroll | 3 | Not needed at all |

## K. Playoffs, overtime and the shootout

| # | Perfect | Today | Level | Done when |
|---|---|---|---|---|
| K1 | You can watch and coach playoff games | **Code.** The game refuses anything but preseason and regular season (`player_tracking_sim.py:6464`, `CalendarScreen.js:1883`) | 1 | Play a full series live, including long overtime |
| K2 | Playoff games feel bigger | Can't be seen until K1 is done | 2 | Series score, louder building, handshake line at the end |
| K3 | Overtime opens with a moment | **Seen.** Empty ice, then a card, then play under the card (F1, F2) | 1 | "Next goal wins", then the drop |
| K4 | The shootout is decided by the shots | **Code.** The winner is chosen first. The rounds are then rolled again until they match, or forced (`_shootout_rounds`, `player_tracking_sim.py:5434`) | 1 | Your shooter order changes who wins over 200 shootouts |
| K5 | You pick shooters when the shootout starts | **Seen, code.** Three small menus in the Game panel, set ahead of time. No coaching is allowed once it starts | 1 | A shooter screen between overtime and the shootout, with each man's record |
| K6 | Every attempt is its own drama | **Seen.** The captions run a full attempt late. San Jose's first shooter scored while the caption still read "We'll need a shootout.", and "Smith beats Ullmark" was up while the next man was shooting. The scoreboard says "3 on 3" and stays 2-2, with no running shootout board. The result of each attempt is one small tag. Nobody on the benches reacts | 1 | Skater alone, crowd quiet, move, shot, reaction, running scoreboard |

## L. Leaving, saving and the result

| # | Perfect | Today | Level | Done when |
|---|---|---|---|---|
| L1 | Once the puck drops, the only way out is to finish or sim the rest | **Seen.** "Leave" is in the Game panel, and "Discard & leave" is on the final screen, after you have seen the result | 1 | No button throws a game away |
| L2 | A game can't be replayed for a better result | **Measured.** I left and restarted five times. All five gave the same goals at the same minute. A coaching order changes the outcome, so you can also fish for a win | 1 | Closing and reopening always returns to the same moment |
| L3 | "Sim to end" is easy to find and quick | **Seen.** At the bottom of the Game panel, under the shootout menus. It works, and took about 3.5 s | 1 | Always visible, with one confirm |
| L4 | A crash, refresh or restart never costs you the game | **Code.** The game lives only in memory. A server restart, or three hours idle, loses it | 1 | Kill the server mid-game, restart, resume at the same second |
| L5 | The result saves itself | **Seen.** You must press "Commit result", which isn't a hockey word | 1 | "Continue" is the only button |
| L6 | A failed save can't damage the season | **Code, not tested.** The league day is advanced before the save is written, so a failed write could leave the two out of step | 1 | Force a failed save, retry, and the day has moved once |
| L7 | You land on an up-to-date calendar | **Seen.** 3 s after saving, the calendar still showed the same game, the old record and a "Play live" button. The result had been saved; reopening the calendar showed it | 1 | The first thing you see is the result and the new record |

## M. The screen

| # | Perfect | Today | Level | Done when |
|---|---|---|---|---|
| M1 | The rink is the star | **Seen.** Crowd, empty strips and bars take a large share of the picture | 1 | The rink fills at least 70% of the height on a laptop |
| M2 | The scoreboard tells everything at a glance: score, time, period, shots, power play | **Seen.** Mostly there, but the text for shots and strength is tiny | 2 | Readable from across a room |
| M3 | One place for messages | **Seen.** Status line, caption bar, yellow tags, side box, pop-ups and a bell all speak at once | 1 | One line for the play, one card for events |
| M4 | The status line is useful | **Seen.** "Puck is in play." repeats all game | 2 | Gone, or it says something you can't see |
| M5 | Nothing jumps around | **Seen.** The view menu drops to a second row during replays, on the final and at laptop size | 2 | No control moves during a game |
| M6 | Tags help and never cover play | **Seen.** They cover players and boards, and those off screen pile up at the edge | 2 | One clean tag for the puck carrier |
| M7 | Momentum means something | **Seen.** It said "OTT pushing" while Vegas was on a power play | 2 | A viewer agrees with it 9 times in 10 |
| M8 | Readable text everywhere | **Seen, code.** Much of it is 12 to 13 px in a wide, pixel-style font | 2 | Nothing under 14 px |
| M9 | A building full of people | **Seen.** Two rows, with an empty gap in the middle of the far side. The same ads in every rink. Benches are overlapping heads | 2 | Full stands in club colours, and proper benches with a coach |

## N. Phone and laptop

| # | Perfect | Today | Level | Done when |
|---|---|---|---|---|
| N1 | Turn the phone sideways and the rink fills the screen | **Seen (844×390).** The rink is a strip about 20 pixels tall. It can't be used | 1 | At least 75% of the height is rink |
| N2 | Held upright, the rink comes first | **Seen (390×844).** About 250 px of controls come before it, half of the picture is crowd, and nothing marks your team | 1 | Scoreboard, rink, then one row of big buttons |
| N3 | A laptop shows everything | **Seen (1366×768).** The view menu wraps and the stats table is cut off | 2 | No scrolling, no wrapping |

## O. Speed, faults and access for everyone

| # | Perfect | Today | Level | Done when |
|---|---|---|---|---|
| O1 | Always smooth | **Measured, on this computer.** 48 to 56 pictures a second at 1x and 8x. Good | 3 | 55 or more on an average laptop |
| O2 | No waiting for the server | **Measured.** Each chunk of play usually takes 0.3 to 1.1 s to build, in the background. No stall was seen | 3 | Never seen by the viewer |
| O3 | Playable without sound, and without colour | **Code, partly checked.** Captions, keyboard control and reduced motion exist. Two dark jerseys, or red against green, weren't tested | 2 | Teams can be told apart in black and white |

---

## Build order

Each step leaves the game better on its own.

1. **Stop the bleeding.** F1 to F3, F7, L1 to L3, L5, L7, A1, A2, H7
2. **Make it yours.** A3 to A9, D1 to D9
3. **Trust the whistle.** B1 to B8, E1 to E5, G6 to G11
4. **Say only true things.** H1 to H6, G5, C11, C13, M3, M4, M7
5. **Coach for real.** J1 to J13, K4, K5
6. **Put on a show.** F4 to F6, F8 to F10, G1 to G4, H8, K6, I1 to I6, M9
7. **Everywhere.** N1 to N3, M1, M2, M5, M6, M8, K1 to K3, L4, L6, O1 to O3
8. **The hockey itself.** C1 to C10, C12, B9 to B11. The biggest and riskiest part. Measure before and after every change

## How we will know it is perfect

All of these, on the same build:

- Ten full games with no missed whistle, wrong number, wrong assist or false caption
- A stranger watches one period with the sound off and can explain every stoppage
- A stranger watches your team and names it from the jersey and the building alone
- 200 live games and 200 quick results give the same win rate
- The game survives a refresh, a restart and a closed laptop
- One full game played on a phone, with coaching, without zooming

## Not checked

- Whether a failed save really damages a season (L6). I read it in the code and didn't force one
- Playoff games, because they can't be opened live
- Real phones. The phone sizes were tested in a desktop browser
- Safari and Firefox
- The paid AI voice, which I left off
- Languages other than English
- Whether B2, B4 and H1 are exact. My checkers are approximate, so treat those counts as close, not final
- The technical detail behind the gameplay problems is in `LIVE_GAMEPLAY_FIX_PLAN.md`
