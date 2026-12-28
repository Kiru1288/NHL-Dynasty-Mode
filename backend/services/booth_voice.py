"""The broadcast booth's own voice (English, original writing): a bigger vocabulary for the calls, short analyst
follow-ups, side conversations between the two seats, and stories built from what is really in this save
(birthplaces, draft spots, last night's scores, trades, injuries, streaks, league gossip).

live_calls.CALLS is extended by `extend()`. `chats()` returns ready conversations: {"key", "cat", "topic", "lines": [(seat, text), ...]}.
Nothing here is quoted from a real broadcast, and no number is said that the save does not hold.
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

# ── play-by-play vocabulary ────────────────────────────────────────────────
_PASS = ["slides it", "feathers it", "steers it", "threads it", "snaps it", "nudges it", "sweeps it", "pushes it", "shovels it", "floats it", "deals it",
         "whips it", "flicks it", "guides it", "swings it", "works it", "tosses it", "zips it", "shuffles it", "squeezes it", "drills it", "eases it", "pulls up and sends it"]
_TO = ["over to {rcv}", "across to {rcv}", "to {rcv}", "ahead for {rcv}", "onto the tape of {rcv}"]

CALLS_EN: Dict[str, List[str]] = {
    "nar_pass": ["{player} " + v + " " + _TO[i % len(_TO)] + "." for i, v in enumerate(_PASS)]
    + ["{player}, {rcv}.", "{player}… to {rcv}.", "On to {rcv}, from {player}.", "{rcv} has it now.", "{rcv}, taking the feed from {player}.", "Quick one, {player} to {rcv}.",
       "{player} sees {rcv} the whole way.", "Tape to tape, {player} to {rcv}.", "{player} gives, {rcv} goes.", "Here's {rcv}, off the pass from {player}."],
    "nar_point": ["{player} kicks it back to {rcv} at the point.", "High to {rcv}, patrolling the blue line.", "{player} sends it up top, {rcv} walks the line.", "Out to the point, {rcv} surveys it.",
                  "{rcv} keeps it in at the line.", "{player} resets it with {rcv} up high."],
    "nar_dz": ["{player} circles behind his own net and has a look.", "{player} digs it out and turns up ice.", "{player} wheels away from trouble.", "{player} settles it down deep in his own end.",
               "{player} takes a peek over his shoulder, and starts out.", "{player} calms things down back there.", "{player}, head up, picking his way out.", "Out of the corner comes {player}.",
               "{player} waits for his wingers.", "{player} gathers it below the goal line.", "{player} shakes the first man."],
    "nar_nz": ["{player} chugs through center ice.", "{player} winds it up through the middle.", "{player} hits the red line in stride.", "{player} picking up steam on the {lane} side.", "{player} bobs and weaves through neutral ice.",
               "Across center, {player}.", "{player} glides up the {lane} wing.", "{player} looking for a crease at the blue line.", "{player} at center, and they're waiting for him.", "{player} brings it up, nice and easy.", "Off to the races goes {player}, {lane} side."],
    "nar_oz": ["{player} pulls up and looks it over.", "{player} curls in the corner, buying time.", "{player} protects it with his body down low.", "{player} rolls off the check.", "{player} leans on his man along the wall.",
               "{player} spins away, still has it.", "{player} dances at the half wall.", "{player} prowling down low.", "{player} digging in the corner, and he's got it.", "{player} walks it out of the corner.", "{player} cycles it back up the boards.",
               "{player} hangs on, hangs on.", "Patience from {player}."],
    "nar_entry": ["{player} barges over the line.", "{player} slithers in between two of them.", "Into the zone goes {player}.", "{player} crosses the blue line, and he's got company.", "{player} drives the zone.", "{player} tiptoes in, just onside.",
                  "{player} gains the zone and pulls up.", "Clean entry by {player}.", "{player} pushes the defence back.", "{player} bursts over the line."],
    "nar_dump": ["{team} chips it in and goes to work.", "In deep it goes, and the chase is on.", "Nothing there, so {team} puts it in behind them.", "{team} flips it in and sends the hounds.", "They stood him up at the line, so {team} dumps it.", "Around the wall it goes, race for it.",
                 "Soft chip into the corner by {team}.", "No room at the line. {team} lives to fight in the corner.", "{team} sends it down and changes."],
    "nar_rim": ["{team} rims it hard around the glass.", "Around the horn it goes from {team}.", "{team} rings it around the boards.", "Hard around, and it hums along the kickplate."],
    "nar_pp": ["{player} quarterbacks it from up top.", "{team} zips it around the outside, looking for a seam.", "They're hunting for the one-timer, {team}.", "{team} has them running in there.", "{player} with time, up a man.", "Around and around it goes, {team} probing.",
               "{team} working for the cross-ice pass.", "{player} holds it at the top, the box collapses."],
    "nar_look_post": ["{player} rings one off the iron!", "Off the post! {player} had him beaten.", "{player} shoots, and it hits the post!", "Clang! {player} finds nothing but pipe.", "How did that stay out? {player}, off the post!"],
    "nar_look_block": ["{player} wanted to shoot, and there was no lane.", "{player} throws one, and it dies in traffic.", "Shot by {player}, and it never gets there.", "{player} lets one go into a forest of legs."],
    "nar_look_stop": ["{player} lets it go, {goalie} is there!", "{player} fires, kicked aside by {goalie}!", "Good look for {player}, and {goalie} gets a glove on it!", "{player} from there, turned away!", "{player} shoots, {goalie} swallows it up, no, it's loose!", "{goalie} squares up to {player} and knocks it down."],
    "nar_look_wide": ["{player} fires it wide.", "{player} misses the net, and it booms off the boards.", "{player} lets it fly, just off the target.", "Zinged high by {player}, off the glass.", "{player} pulls the trigger, wide of the cage."],
    "nar_bank": ["{player} banks it off the wall for {rcv}.", "Off the boards and out, {player} to {rcv}."],
    "nar_saucer": ["{player} floats one over a stick to {rcv}.", "Saucer pass, {player} to {rcv}, and it lands flat."],
    "nar_stretch": ["{player} goes long for {rcv}!", "Home run pass from {player}, and {rcv} is on the end of it."],
    "nar_drop": ["{player} leaves it for {rcv}.", "Drop pass, {rcv} coming in behind."],
    "save": ["{shooter} tests {goalie}, and {goalie} passes.", "{goalie} swallows up the {shooter} shot.", "{shooter} rips one, and {goalie} gloves it down.", "Kicked aside by {goalie}, off the stick of {shooter}.", "{shooter} from there, and {goalie} says no thank you.",
             "{goalie} fights off the {shooter} drive.", "{shooter} finds an opening, {goalie} closes it.", "{goalie} blockers it away.", "Turned away! {goalie} on {shooter}.", "{shooter} puts it on net, {goalie} smothers the trouble.", "Pad save, {goalie}. {shooter} had a look.",
             "{shooter} whistles one, and {goalie} gets the shoulder on it."],
    "save_big": ["Oh, what a save by {goalie}! {shooter} can't believe it!", "{goalie} with larceny! {shooter} had him beaten!", "Denied! {goalie} stretches out and takes it away from {shooter}!", "{shooter} all alone, and {goalie} stones him!", "How did that stay out? {goalie}! On {shooter}!",
                 "{goalie} slams the door on {shooter}!"],
    "miss": ["{shooter} rifles it wide.", "High and wide from {shooter}.", "{shooter} takes a rip, and it rattles off the glass.", "{shooter} pulls it past the far side.", "{shooter} lets fly and it skips by the post.", "Oh, {shooter} just missed the corner."],
    "miss_glove": ["{shooter} lets it go, and {goalie} gets a piece of it!", "{goalie} kicks it aside! It was drifting wide, but he takes no chances.", "{shooter} fires, turned away by {goalie}!", "Good look for {shooter}, and {goalie} steers it to the corner!"],
    "miss_post": ["Off the post! {shooter} had him beaten!", "{shooter} rings it off the iron!", "Oh, he hit the post! {shooter} can't believe it!"],
    "block": ["{blocker} eats one! He'll feel that tomorrow.", "{blocker} throws himself in front of the {shooter} shot.", "{shooter} lets it go, right into the shin pads of {blocker}.", "{blocker} pays the price to block it.", "Blocked, {blocker}, and it squirts loose."],
    "bu_carry": ["{player} has time… sizes it up…", "{player} looking… looking…", "{player} steps into the open ice…", "Look out for {player}…"],
    "bu_wide": ["{player} turns the corner on the {lane}…", "{player} blows by his man on the {lane} side…", "{player} with a full head of steam, {lane} side…"],
    "bu_cut": ["{player} toes it back to the middle…", "{player} slices into the slot…", "Now {player}, stepping inside…"],
    "bu_pass": ["{passer} spots him… {player}, wide open…", "{passer} threads it… {player}…", "Across the grain, {passer} to {player}…", "{passer} pulls them over to him… now {player}…", "Through the seam to {player}…"],
    "bu_rush": ["{player} coming with numbers…", "Look at {player} go…", "They're caught! {player} up the ice…", "{player} turns on the jets…"],
    "bu_break": ["{player} is behind them! All alone…", "He's in! {player}, nobody back…", "Breakaway, {player}…"],
    "bu_pp": ["{passer} across… {player} from his spot…", "Here comes the seam pass… {player}…", "{passer} freezes the box… over to {player}…", "{player}, loading up at the dot…"],
    "pay_save": ["The shot… {goalie} gobbles it up!", "Fires! {goalie} with the shoulder.", "One-timer… {goalie} slides over in time!", "{shooter} lets it rip, and {goalie} answers!", "Shot! Save! {goalie}!"],
    "pay_save_big": ["Shot… oh, {goalie} with a miracle!", "{shooter}… robbed! {goalie} comes across the crease!", "What a save! {goalie}! {shooter} had already started to celebrate!", "He's got the whole net… and {goalie} takes it away!", "Point blank… {goalie} says no!"],
    "pay_miss": ["Lets it go… oh, by a whisker!", "Fires… and he pulled it!", "{shooter}… over the crossbar!", "{shooter} had it, and he missed!"],
    "pay_block": ["Shot… {blocker} gets all of it!", "{shooter} lets it go… {blocker} in the way!", "And {blocker} slides across to take it away!"],
    "goal_rise": ["Shot… score!", "And he buries it!", "Shoots… it's in the net!", "Fires it… and he beats him clean!", "Oh, what a finish!", "Rips it… scores!", "And they've got one!", "He put it right where the peanut butter goes… scores!"],
    "goal_rise_pp": ["The one-timer… scores on the power play!", "Across… shot… power-play goal!", "They made them pay! Power-play goal!", "Bang! On the man advantage!"],
    "goal_rise_sh": ["Down a man… and they score! Shorthanded!", "Oh my goodness, shorthanded, he scores!"],
    "goal_rise_en": ["Down the ice… and that will do it! Empty net!", "Sends it the distance… it's in!", "Right down Broadway, into the yawning cage!"],
    "goal_rise_ot": ["Shot… it's over! They win it in overtime!", "He scores! Turn out the lights!"],
    "goal_name": ["{surname}! {name}, take a bow{from_where}!", "{name}! {surname} lights the lamp{from_where}!", "{surname} with the goal! {name}{from_where}!", "It's {name}! {surname}{from_where}!"],
    "goal_assist2": ["{a1} with the feed, {a2} started it all.", "Give {a1} and {a2} the assists.", "{a2} to {a1}, and into the net it goes.", "Beautiful work by {a1}, and {a2} gets a piece of it too."],
    "goal_assist1": ["{a1} put it on a platter.", "{a1} did the heavy lifting there.", "One assist, and it belongs to {a1}."],
    "goal_assist0": ["Nobody helped him with that one.", "He did it all by himself.", "No assists needed."],
    "rule_offside": ["A stride early, and {team} is offside.", "Flag goes up. {team} jumped the line.", "Offside. Skate just over before the puck got there.", "They were a hair too eager. Offside, {team}."],
    "rule_icing": ["{team} just flings it. Icing.", "Pressure told them to get rid of it, and that's icing on {team}.", "Icing. Tired legs, and they're stuck out there.", "All the way down, nobody touches it. {team} is guilty of icing.", "{team} hits the panic button, and it's icing."],
    "rule_glass": ["Up and out of play. Somebody's got a souvenir.", "Into the crowd, and a kid is going home happy.", "Over the glass. Heads up, folks."],
    "rule_freeze": ["{goalie} hangs on for a whistle, and his team needed it.", "Covered by {goalie}. Everybody take a breath.", "{goalie} falls on it, and there's some shoving in front.", "{goalie} wants no part of a rebound. Whistle."],
    "rule_sh_clear": ["Out it goes, all the way down. That's twenty seconds they'll take.", "{team} sends it the length of the rink. Good kill so far.", "Cleared! {team} can change."],
    "fo_win": ["{winner} snaps it back {where}.", "Clean win for {winner} {where}.", "{winner} ties him up, and {team} comes out with it.", "They battle for it, and {winner} gets the better of him.", "{winner} wins it {where}, {team} in charge."],
    "line_change": ["{team} swaps out the troops, {center} on.", "Here come the reinforcements, {center} and company.", "{center} jumps on for {team}, looking fresh."],
    "line_change_stop": ["{center} comes over the boards for {team}.", "{team} answers with the {center} line.", "Out come {center} and his wingers."],
    "hit": ["Boom! {hitter} on {victim}!", "{hitter} steps into {victim}, and the glass shakes.", "{hitter} levels {victim}!", "Oh, {victim} got rattled by {hitter}.", "{victim} runs into a brick wall named {hitter}.", "{hitter} plasters {victim} into the wall.", "Heavy hit, {hitter}."],
    "trick": ["Did you see that? {player}, {move}!", "Oh my, {player}, {move}!", "{player} with {move}, and the crowd saw it!", "He undressed him! {player} with {move}!"],
    "fill_oz": ["{team} won't let them out.", "{team} has set up shop in the {opp} end.", "{opp} chasing now, and {team} keeps it alive.", "Still {team}, still in deep.", "{team} working it low to high.", "{opp} can't find the exit.",
                "This is a good, long look for {team}.", "{team} wins another battle down there.", "{team} keeps coming in waves."],
    "fill_nz": ["{team} goes back to try it again.", "Traffic jam at center ice.", "{team} looking for a way through.", "Neutral-zone chess, {team} with the white pieces.", "{opp} has it clogged up in the middle.", "{team} regroups, patient as you like.",
                "Back and forth they go in the middle of the rink."],
    "fill_dz": ["{team} trying to get its feet under it.", "{team} starts from the back.", "{opp} on the forecheck, {team} under some heat.", "{team} takes the long way around its own net.", "{team} working out of a tight spot.", "One forechecker in on {team}.",
                "{team} needs a clean one here."],
    "reset_tied": ["{time} left in the {per}, and we're even, {score}.", "All square at {score}, {time} to play in the {per}.", "{score}, your score, with {time} showing in the {per}.", "If you're just joining us, {score}, {time} to go in the {per}."],
    "reset_lead": ["{time} to go in the {per}, {team} on top, {score}.", "{team} leads it {score}, with {time} left in the {per}.", "{score}, {team}, and {time} on the clock in the {per}.", "If you're just joining us, {team} has the lead, {score}, with {time} left in the {per}."],
    "reset_0": ["No score yet, {time} to go in the {per}.", "Still nothing on the board, {time} left in the {per}.", "Scoreless with {time} to play in the {per}. Somebody's going to have to break the ice."],
    "cr_stop": ["Good time for a breather. That was end to end.", "Watch the matchup here. {home} has the last change, and the bench is taking a good long look.", "Both benches are talking. Everybody's got an idea.", "Listen to this place. They don't need the board to tell them to get loud.",
                "The linesman's having a word with both centers. Behave yourselves.", "That's {home} and {away} for you. Nobody gets an inch for free.", "You look at the faces on those benches, and you know what kind of night it is.", "The little plays are deciding this one. Chips, tips, sticks on ice.",
                "I like the pace. It's the kind of game you don't want to go get a hot dog in.", "If I'm {away}, I want the next one deep, and I want to go hit somebody.", "If I'm {home}, I keep it simple here. Win the draw, get it to the point, bodies at the net.",
                "The ice is getting a little chewed up. Expect some bounces.", "Somebody down there just lost an argument with the referee.", "Look at the steam coming off these guys. That's work.",
                "The coach has the whiteboard out. That's never a short conversation.", "Goalies having a drink, everyone else having a chat.", "They'll fix the ice in front of the net here, and it needs it.", "This is where a veteran says one quiet word and the whole bench settles down.",
                "You get a whistle like this, you think about one thing. The next shift.", "That one's got the crowd humming.", "I counted four different conversations going on around that faceoff dot."],
    "cr_stop_late": ["Next goal changes everything here.", "The benches have stopped sitting down. That tells you what this one means.", "Now you find out who wants it.", "No heroes. Just get the puck out, get the puck in.", "Every faceoff from here on is the biggest one of the night."],
    "cr_stop_pp": ["Big two minutes. This is where games get stolen.", "Watch the first pass. If it's clean, they're set up and it's trouble.", "The killers want one thing, a stick in the lane and two hundred feet of ice.", "Look for the big shot from the dot. Everybody in the rink knows it's coming.", "You'd rather score early on these. The longer it goes, the more the other bench believes."],
    "nar_gset": ["{player} is set, eyes on the puck.", "{player} tracking it through the traffic.", "{player} out at the top of the paint."],
    # analyst follow-ups: what just happened, in one breath
    "cr_save": ["That's his angle. He gave the shooter nothing to look at.", "Big, calm, square. You can't teach that.", "He never panicked. He let the puck come to him.", "Rebound control matters there, and he put it in the corner.", "If you're the shooter you've got to get it up on him.",
                "He'll take that one all night. Make him move side to side.", "He saw it the whole way. Somebody has to stand in front of him.", "That's a routine one for him, but they count the same."],
    "cr_save_big": ["I have no idea how he got there. No idea.", "That's the kind of stop that turns a season, never mind a game.", "Watch the bench. They know what he just did for them.", "He was beat. He was beat, and then he wasn't.", "That's a goal in most buildings.", "The pass went across and he pushed with it. That's pure legs."],
    "cr_block": ["That's a contract block, right there.", "Coaches love that more than goals. I swear they do.", "It hurts today, and it hurts worse in the morning.", "Good stick, good knee, good courage.", "They're collapsing in front. The point shots aren't getting home."],
    "cr_hit": ["That's legal, that's hard, and that's how you slow down a skilled team.", "He'll be looking over his shoulder next time.", "Finish your checks in the first, it pays off in the third.", "That one woke the bench up.", "You could hear that one from up here."],
    "cr_miss": ["He had more time than he thought.", "Hit the net! You've got to hit the net from there.", "He was picking a corner. Just put it on the goalie's pads.", "That's a pretty shot that helps nobody.", "Gripping the stick a little tight, maybe."],
    "cr_icing": ["That's what pressure does. Nobody was open, so he threw it away.", "Now you've got five gassed men and a faceoff in your own end. Trouble.", "Coach can't call the timeout every time. You have to make a play there.", "Watch this draw. The other coach is going to send his best."],
    "cr_offside": ["He's got to drag that back foot.", "They want to go so badly they can't wait for the puck.", "That's a rush wasted. The spacing was right there."],
    "cr_dump": ["That's the right play. There were four sweaters at the line.", "The gap was tight, so he put it behind them. Smart.", "You don't always have to be pretty. Go get it.", "They're standing up at the blue line tonight, and it's taking away the rush."],
    "cr_entry": ["That's speed through the middle. The defence had to respect it.", "Good gap, though. They didn't give him the inside.", "Now somebody has to drive the net and open that up."],
    "pen_tmm": ["Six skaters on the ice! {team} is caught with too many men. {player} will serve it.", "Too many men on the ice! That's a bench minor on {team}, and {player} goes to serve it.",
                "They've jumped early, and the officials counted! Too many men, {team}. {player} sits for them."],
    "cr_pp": ["They need to shoot it. One pass too many every time.", "The killers are cheating to the dot. The bumper is open.", "Move the puck faster than they can move their feet. That's the whole power play.", "Take the shot from the circle. That goalie has to come all the way across.", "The box is getting tight. Go low, then go across."],
    "cr_goal": ["That's east to west, and no goalie alive gets over in time.", "It starts with the puck battle. Go back and watch the wall.", "Somebody lost his man, and it only takes one second.", "What I love is that he didn't hesitate. It was off his stick.", "You give good players that ice, they'll hurt you.", "Look at the bench. That's a big one."],
    "cr_push_home": ["You can feel this building leaning on them.", "{team} has the ice tilted right now.", "That's three or four shifts in a row for {team}.", "{opp} needs a whistle, a hit, anything."],
    "cr_push_away": ["{team} has taken this crowd right out of it.", "It's gotten quiet in here, and {team} likes it that way.", "{opp} can't get out of their own end.", "The visitors are winning every race."],
    "cr_tight": ["Nobody wants to make the first mistake.", "There's no ice out there. None.", "This is playoff checking, whatever the calendar says.", "One bounce is going to decide this."],
    "cr_tired": ["They're hemmed in, and you can see it in the legs.", "That's a long shift. Somebody has to get it out.", "They're coasting back. That's when bad things happen."],
}

# ── the booth just talking ─────────────────────────────────────────────────
# Each is a small conversation; "P" = play-by-play, "C" = analyst. Slots: {city} {team} {opp}
CHATS: List[Tuple[str, List[Tuple[str, str]]]] = [
    ("popcorn", [("C", "I want it noted that I've had two bags of popcorn and it's not my fault."), ("P", "Whose fault is it?"), ("C", "They put it on the elevator. I was trapped."), ("P", "Trapped with the popcorn. Harrowing.")]),
    ("sticks", [("P", "How many sticks do you figure these clubs go through in a year?"), ("C", "Thousands. I used the same one for two seasons."), ("P", "You had two goals in two seasons."), ("C", "And I knew exactly which stick did it.")]),
    ("tape", [("C", "You can tell everything about a player by how he tapes his stick."), ("P", "Go on."), ("C", "Heel to toe, he's careful. Toe only, he thinks he's an artist."), ("P", "And no tape at all?"), ("C", "Trade him.")]),
    ("zamboni", [("P", "If you could drive the Zamboni for one lap, would you?"), ("C", "I'd pay money. I've offered them money."), ("P", "And?"), ("C", "They said something about insurance and closed the big door.")]),
    ("mom", [("C", "My mother still watches every one of these."), ("P", "What does she tell you?"), ("C", "That you talk too much and I should wear a warmer coat."), ("P", "I've always liked her.")]),
    ("ice", [("P", "The ice looks quick tonight."), ("C", "It's cold in here, and that helps. First ten minutes of a period, the puck lies flat."), ("P", "And the last ten?"), ("C", "Then it's a tennis ball. Watch it jump on people.")]),
    ("skates", [("C", "They sharpen skates between periods now. Every period!"), ("P", "How often did you do it?"), ("C", "When I fell down."), ("P", "So, every period.")]),
    ("anthem", [("P", "I got goosebumps during the anthem tonight."), ("C", "It's the lights going down that does it. Everybody on the bench turns into a ten-year-old."), ("P", "Did you ever sing along?"), ("C", "Once. They asked me not to.")]),
    ("bus", [("C", "You know what I miss? Bus rides."), ("P", "Nobody misses bus rides."), ("C", "Eight hours, bad movie, cards at the back. That's where you find out who your teammates are."), ("P", "And who cheats at cards."), ("C", "Everybody cheats at cards.")]),
    ("goalies", [("P", "Are goalies really that different?"), ("C", "I roomed with one who talked to his posts."), ("P", "Did they talk back?"), ("C", "He said they only did when he played well.")]),
    ("nap", [("C", "Every one of these players had a nap this afternoon."), ("P", "I had one too."), ("C", "Yes, but theirs wasn't during the production meeting."), ("P", "I was resting my voice. The whole of it.")]),
    ("beard", [("P", "You ever grow the playoff beard?"), ("C", "I tried. By the second round I had about eleven hairs."), ("P", "A good eleven."), ("C", "My wife named them.")]),
    ("soup", [("C", "There's a place two blocks from here with a soup that'll change your life."), ("P", "You say that in every city."), ("C", "There's soup in every city."), ("P", "I can't argue with that.")]),
    ("kids", [("P", "There's a kid by the glass who hasn't sat down since warm-ups."), ("C", "He's got a sign, too. He wants a puck."), ("P", "I hope somebody saw it."), ("C", "Players see every sign. They pretend they don't. They do.")]),
    ("whiteboard", [("C", "Look at that coach go with the marker."), ("P", "What's he drawing?"), ("C", "Same thing every coach draws. Five circles, a lot of arrows, and nobody on the bench can read it."), ("P", "But they all nod."), ("C", "They all nod.")]),
    ("gloves", [("P", "What does the inside of a hockey glove smell like, for the folks at home?"), ("C", "Regret."), ("P", "Could you expand on that?"), ("C", "Regret, and an old basement.")]),
    ("shootingtips", [("C", "If you're a young player at home, watch where the good ones shoot from."), ("P", "The slot?"), ("C", "The slot, sure, but watch the feet. They're moving when they let it go. The goalie has to move with them."), ("P", "And off the pass?"), ("C", "Off the pass, don't stop it, don't dust it off. It's gone before he's across.")]),
    ("gap", [("P", "Explain gap control to somebody's aunt."), ("C", "It's how close you dance with a stranger."), ("P", "I'm listening."), ("C", "Too close, he spins around you. Too far, he does whatever he wants. One stick length, that's the dance.")]),
    ("dumpin", [("P", "People at home always ask why anyone would give the puck away on purpose."), ("C", "The dump-in. It isn't giving it away. It's saying I can't beat you at the line, so I'll beat you to the corner."), ("P", "And if he doesn't?"), ("C", "Then you gave it away on purpose.")]),
    ("fourth", [("C", "I love a good fourth line. Ten minutes a night, and they play like the rent is due."), ("P", "You were a fourth-liner."), ("C", "I was a fourth-liner with ambitions."), ("P", "What were they?"), ("C", "Third line.")]),
    ("penaltybox", [("P", "What do you actually do in a penalty box for two minutes?"), ("C", "You sit there and calculate how much trouble you're in."), ("P", "And?"), ("C", "And if they score, you skate back to the bench very, very slowly.")]),
    ("mascot", [("C", "The mascot looked right at me before the game."), ("P", "They look at everybody."), ("C", "No. This was personal."), ("P", "What did you do?"), ("C", "Last year I said the costume looked tired. He heard.")]),
    ("overtime", [("P", "If this goes to overtime, are you a three-on-three man?"), ("C", "I love it. It's pond hockey with a television contract."), ("P", "You'd have been good at it."), ("C", "I'd have been asleep by the second rush. That's a lot of skating.")]),
    ("socks", [("C", "You know what never gets talked about? Socks."), ("P", "There's a reason for that."), ("C", "Half this league plays without them. Bare feet in the boot. Better feel."), ("P", "Well. Now it's been talked about.")]),
    ("trainers", [("P", "Tip of the hat to the equipment staff. They're here before anybody."), ("C", "And the last ones out. Two hundred towels, forty pairs of skates, and somebody always loses a tooth."), ("P", "Do they find it?"), ("C", "They always find it.")]),
    ("teeth", [("P", "How many of those are your own teeth?"), ("C", "I bought them. They're mine."), ("P", "Fair enough."), ("C", "This one here is a slapshot. This one was a birthday party.")]),
    ("weatherout", [("P", "It was cold enough walking in tonight to freeze a thought."), ("C", "That's hockey weather. When I was a boy we'd shovel the pond first and play after."), ("P", "Who shovelled?"), ("C", "Whoever lost the day before. So, me.")]),
    ("home_cooking", [("C", "You notice who gets last change tonight? {team}. The home side."), ("P", "How much is that worth?"), ("C", "More than people think. Every faceoff, the coach gets to look at who's coming and answer it."), ("P", "So {opp} never gets the matchup they want."), ("C", "Not off a whistle. On the fly, that's how you steal it back.")]),
    ("noise", [("P", "I've got the headset turned all the way up and I can barely hear you."), ("C", "That's this building. It gets in your chest."), ("P", "What did you say?"), ("C", "Exactly.")]),
    ("firstjob", [("P", "First game I ever called, I got the teams backwards for a whole period."), ("C", "Did anybody notice?"), ("P", "The home crowd wrote in."), ("C", "All of them?"), ("P", "It was forty people. Yes.")]),
    ("scouts", [("C", "There's about a dozen scouts up in the box tonight."), ("P", "How do you spot a scout?"), ("C", "Quarter-zip, clipboard, and he never, ever claps."), ("P", "Not even for a goal like that?"), ("C", "He writes it down harder.")]),
    ("dogs", [("P", "The producer brought the dog tonight."), ("C", "Best hockey mind in the truck."), ("P", "He barked at the last icing."), ("C", "He's right. They had time.")]),
    ("superstition", [("C", "I had a teammate who put his left skate on first for eleven years."), ("P", "What happened when he didn't?"), ("C", "We found out one night. He got a hat trick."), ("P", "So he changed?"), ("C", "No. He said it was too risky.")]),
    ("angle", [("P", "Best seat in the house, up here."), ("C", "I'd argue the corner, second row. You hear everything."), ("P", "What do you hear?"), ("C", "Mostly the word 'wheel'. And some things about people's haircuts.")]),
    ("faceoffs", [("C", "Faceoffs are a wrestling match in a phone booth."), ("P", "For people under thirty, a phone booth was a small room where you paid to talk."), ("C", "And if you won the draw, you got to leave.")]),
    ("line_juggling", [("P", "Do you like it when a coach shuffles the lines?"), ("C", "I like it when it works."), ("P", "And when it doesn't?"), ("C", "Then he's lost the room, he's lost the plot, and he should have left them alone. That's the job.")]),
    ("rebound", [("C", "You want to score in this league? Stop with your blades pointed at the net."), ("P", "That's it?"), ("C", "Everybody curls away. The puck comes back out, and he's looking at the scoreboard. Stop. Stand there. Get paid.")]),
    ("fogged", [("P", "My glasses are fogging up."), ("C", "It's the excitement."), ("P", "It's your coffee."), ("C", "It's exciting coffee.")]),
    ("pond", [("C", "Every one of these players would play this game for free, on a pond, tomorrow morning."), ("P", "Would their agents?"), ("C", "Their agents would want a piece of the pond.")]),
    ("crease", [("P", "Why are the goalies so far out tonight?"), ("C", "Cutting down the angle. The farther out he comes, the less net you see."), ("P", "So how do you beat that?"), ("C", "Pass it. He's challenging you, and there's nobody behind him. One pass across and he's dead.")]),
    ("backhand", [("C", "Nobody works on the backhand anymore."), ("P", "Too flat a blade?"), ("C", "Too curved. They'd rather turn around and find the forehand. And honestly? They should. That shot's got no bite on it."), ("P", "In close, though."), ("C", "In close, up and under the bar, it's a beautiful thing.")]),
    ("hotel", [("P", "How's the hotel?"), ("C", "Quiet. Too quiet. The ice machine was right outside my door, so I slept like a goalie."), ("P", "How does a goalie sleep?"), ("C", "Standing up, mumbling.")]),
    ("signs", [("P", "There's a sign down there that says 'my boss thinks I'm sick'."), ("C", "On national television."), ("P", "Do we show it?"), ("C", "We already did.")]),
    ("practice", [("C", "I watched the morning skate. One of these teams was loose, joking around. The other was all business."), ("P", "Which one do you like?"), ("C", "Ask me in the third period, and I'll tell you I knew all along.")]),
    ("rink_smell", [("P", "You know the best smell in the world?"), ("C", "A rink, six in the morning, first sheet of ice."), ("P", "I was going to say bread."), ("C", "Then you've never been to a rink at six in the morning.")]),
]

COUNTRY = {"canada": "Canada", "usa": "the States", "united states": "the States", "sweden": "Sweden", "finland": "Finland", "russia": "Russia", "czechia": "Czechia", "czech republic": "Czechia", "slovakia": "Slovakia", "germany": "Germany",
           "switzerland": "Switzerland", "denmark": "Denmark", "latvia": "Latvia", "norway": "Norway", "austria": "Austria", "france": "France", "belarus": "Belarus", "slovenia": "Slovenia"}
_ORD = ["", "first", "second", "third", "fourth", "fifth", "sixth", "seventh"]


def _n(x: Any) -> int:
    try:
        return int(float(x or 0))
    except (TypeError, ValueError):
        return 0


def _nick(tm: Any) -> str:
    city, name = str(getattr(tm, "city", "") or ""), str(getattr(tm, "name", "") or "")
    return name[len(city):].strip() if city and name.startswith(city) and len(name) > len(city) else name


def _ab(tm: Any) -> str:
    return str(getattr(tm, "abbr", "") or getattr(tm, "abbreviation", "") or "").upper()


def nth(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _player_chats(p: Any, tm: Any, r: Dict[str, Any], year: int, rng: random.Random) -> List[Dict[str, Any]]:
    """What the booth knows about one man: where he is from, how he was drafted, what he is up to this year."""
    i = getattr(p, "identity", None)
    if i is None:
        return []
    name, pid = str(getattr(i, "name", "") or ""), str(getattr(p, "player_id", "") or getattr(p, "id", "") or "")
    last = name.split(" ", 1)[-1]
    age, city = _n(getattr(i, "age", 0)), str(getattr(i, "birth_city", "") or "").strip()
    land = COUNTRY.get(str(getattr(i, "birth_country", "") or "").strip().lower(), str(getattr(i, "birth_country", "") or ""))
    rd, pk, dy = _n(getattr(i, "draft_round", 0)), _n(getattr(i, "draft_pick", 0)), _n(getattr(i, "draft_year", 0))
    T, out = _nick(tm), []

    def add(k: str, *lines: Tuple[str, str]) -> None:
        out.append({"key": f"p_{k}:{pid}", "cat": "player_story", "topic": last, "players": [pid], "lines": list(lines)})

    if city and land and city.lower() not in ("unknown", "none"):
        opts = [[("P", f"{name} comes from {city}, {land}."), ("C", f"I'd bet the whole town has this on tonight."), ("P", "And if they don't, somebody will call them.")],
                [("C", f"You ever been to {city}?"), ("P", f"In {land}? I haven't."), ("C", f"That's where {name} learned to skate."), ("P", "Then they did something right over there.")],
                [("P", f"It's a long way from {city} to this league."), ("C", f"{last} made the trip. Somebody drove him to a lot of early practices."), ("P", "Here's to whoever had the car keys.")]]
        add("home", *rng.choice(opts))
    if dy and pk and rd:
        if rd >= 5:
            add("late", ("P", f"{name} went {nth(pk)} in the {dy} draft. Round {_ORD[rd] if rd < 8 else rd}."), ("C", "That's the part of the day when the general managers are looking for their coats."),
                ("P", f"And here he is."), ("C", "Everybody who passed on him gets to watch it, too."))
        elif rd == 1 and pk <= 10:
            add("high", ("P", f"{name}, the {nth(pk)} pick back in {dy}."), ("C", "There's a weight that comes with that. You're nineteen, and everybody in the city has an opinion on you."),
                ("P", "How's he carried it?"), ("C", f"He's still here, he's still playing big minutes. That tells you."))
        elif rd <= 3:
            add("mid", ("C", f"{last} was a {_ORD[rd]}-round pick, {dy}."), ("P", "Ahead of schedule or behind it?"), ("C", "The schedule's only ever right about half of them. He made his own."))
    if age >= 36:
        add("vet", ("P", f"{name} is {age} years old."), ("C", "I've got a couch that's younger, and it doesn't move that well."), ("P", "What keeps a man going?"), ("C", "You ask him, he'll say the room. He'd miss the room."))
    elif 0 < age <= 19:
        add("kid", ("P", f"{name} is {age}. {age}!"), ("C", "When I was that age I was failing a driving test."), ("P", "Did you pass eventually?"), ("C", f"Let's stay on {last}."))
    gp, g, a, pts, hit, blk = (_n(r.get(k)) for k in ("gp", "g", "a", "pts", "hit", "blk"))
    if str(r.get("position", "")) != "G" and gp >= 6:
        if g >= 5:
            add(f"g{g}", ("C", f"Watch where {last} goes when his team has it. He drifts. He gets lost on purpose."), ("P", f"{g} goals in {gp} games."), ("C", "So somebody might want to start finding him."))
        if g == 0 and gp >= 12 and str(r.get("position", "")) != "D":
            add("dry", ("P", f"Still looking for his first of the season, {name}. {gp} games."), ("C", "He's hearing about it from the guys, believe me. In a friendly way."), ("P", "Friendly?"), ("C", "Mostly friendly."))
        if a >= 2 * max(1, g) and a >= 8:
            add(f"a{a}", ("P", f"{name} has {a} assists this year."), ("C", "He sees it a second before anyone else does. You can't coach that second."), ("P", "Can you defend it?"), ("C", "Take away his forehand and hope."))
        if hit >= 40:
            add(f"h{hit // 10}", ("C", f"{last} has {hit} hits on the season."), ("P", "You counted?"), ("C", "The people he hit counted."))
        if blk >= 30:
            add(f"b{blk // 10}", ("P", f"{name}, {blk} blocked shots already."), ("C", "Somebody get that man a bigger ice pack."))
    return out


def chats(session: Any, home: Any, away: Any, home_id: str, away_id: str, rng: random.Random) -> List[Dict[str, Any]]:
    """Every conversation this booth could have tonight."""
    out: List[Dict[str, Any]] = []
    H, A = _nick(home), _nick(away)
    slots = {"city": str(getattr(home, "city", "") or ""), "team": H, "opp": A}
    for k, lines in CHATS:
        out.append({"key": f"talk:{k}", "cat": "side_talk", "topic": "", "players": [], "lines": [(s, t.format(**slots)) for s, t in lines]})
    pss = dict(getattr(session, "player_season_stats", None) or {})
    year = _n(getattr(session, "season_calendar_year", 0))
    by = getattr(session, "team_by_id", {}) or {}
    on = {}
    for tm in (home, away):
        for p in list(getattr(tm, "roster", None) or []):
            pid = str(getattr(p, "player_id", "") or getattr(p, "id", "") or "")
            on[pid] = tm
            try:
                out += _player_chats(p, tm, pss.get(pid) or {}, year, rng)
            except Exception:
                continue

    def add(cat: str, key: str, *lines: Tuple[str, str], topic: str = "the out-of-town board") -> None:
        out.append({"key": f"{cat}:{key}", "cat": cat, "topic": topic, "players": [], "lines": list(lines)})

    def tn(tid: Any) -> str:
        return _nick(by[str(tid)]) if str(tid) in by else ""

    here = {str(home_id), str(away_id)}
    res = [g for g in list(getattr(session, "game_results", None) or []) if isinstance(g, dict)]
    who = lambda pid: str((pss.get(str(pid)) or {}).get("name") or "")                                                             # noqa: E731
    for g in res[-28:]:
        h, a = str(g.get("home_id")), str(g.get("away_id"))
        if h in here or a in here or not tn(h) or not tn(a):
            continue
        hg, ag = _n(g.get("home_goals")), _n(g.get("away_goals"))
        if hg == ag:
            continue
        W, L, hi, lo = (tn(h), tn(a), hg, ag) if hg > ag else (tn(a), tn(h), ag, hg)
        gid = str(g.get("game_id") or f"{h}{a}{hg}{ag}")
        c: Dict[str, int] = {}
        for e in g.get("scoring_events") or []:
            c[str(e.get("scorer_id"))] = c.get(str(e.get("scorer_id")), 0) + 1
        hat = next((k for k, v in c.items() if v >= 3 and who(k)), None)
        if hat:
            add("around", f"hat:{gid}", ("P", f"Around the league: {who(hat)} had {'four' if c[hat] == 4 else 'five' if c[hat] >= 5 else 'three'} the other night for the {W}."), ("C", "How many hats?"), ("P", "All of them. They were sweeping the ice for ten minutes."))
        elif hi - lo >= 5:
            add("around", f"rout:{gid}", ("P", f"The {W} beat the {L} {hi} to {lo} the other night."), ("C", f"I'd have liked to hear that {L} room afterwards."), ("P", "I'd imagine you could have heard it from here."))
        elif hi + lo >= 10:
            add("around", f"wild:{gid}", ("C", f"Did you catch the {W} and the {L}? {hi} to {lo}."), ("P", "Did anybody play goal?"), ("C", "Somebody was standing there. I wouldn't go further than that."))
        elif lo == 0:
            add("around", f"so:{gid}", *rng.choice([[("P", f"Out of town, the {W} shut out the {L}, {hi}–0."), ("C", "Nothing puts a team in a bad mood like nothing.")], [("C", f"The {L} got blanked by the {W}, I saw. {hi}–0."), ("P", "What do you say to a team after that?"), ("C", "You say practice is at nine.")]]))
        elif g.get("ot") or g.get("overtime") or str(g.get("decision") or "") in ("OT", "SO"):
            add("around", f"ot:{gid}", *rng.choice([[("P", f"The {W} needed extra time to get past the {L}, {hi} to {lo}."), ("C", "Those points add up in April. Nobody remembers them now, everybody remembers them then.")], [("C", f"The {L} took the {W} past sixty minutes the other night."), ("P", f"And lost it, {hi} to {lo}."), ("C", "One point. Put it in your pocket and get on the plane.")]]))
    run: Dict[str, int] = {}
    for g in res:
        w = str(g.get("winner_id") or (g.get("home_id") if _n(g.get("home_goals")) > _n(g.get("away_goals")) else g.get("away_id")))
        for t in (str(g.get("home_id")), str(g.get("away_id"))):
            run[t] = (max(0, run.get(t, 0)) + 1) if t == w else (min(0, run.get(t, 0)) - 1)
    for t, n in run.items():
        if t in here or not tn(t):
            continue
        if n >= 5:
            add("around", f"hot:{t}:{n}", ("P", f"The {tn(t)} have won {n} in a row."), ("C", "When you're going like that you don't change your socks. I mean that literally."), ("P", "I wish you'd meant it some other way."))
        elif n <= -5:
            add("around", f"cold:{t}:{n}", ("P", f"Tough stretch for the {tn(t)}. {-n} straight losses."), ("C", "Those bus rides get long. You need one ugly win. A puck off somebody's backside, and it all goes away."))
    lead = sorted((r for r in pss.values() if str(r.get("position")) != "G" and str(r.get("team_id")) in by), key=lambda r: (-_n(r.get("g")), -_n(r.get("pts"))))[:4]
    if lead and _n(lead[0].get("g")) >= 8:
        x, y = lead[0], lead[1]
        add("around", f"goals:{x.get('player_id')}:{x.get('g')}", ("P", f"The goal race: {x['name']} of the {tn(x['team_id'])} leads it with {x['g']}."), ("C", f"And {y['name']} is right there at {y['g']}." if _n(x["g"]) - _n(y["g"]) <= 3 else f"Nobody's close. {y['name']} is next at {y['g']}."), ("P", "Who's your money on?"), ("C", "I'm not allowed to have money on it."))
    for x in reversed(list(getattr(session, "injury_log_major", None) or [])[-6:]):
        if tn(x.get("team_id")) and x.get("player_name") and str(x.get("season_year")) == str(year):
            add("around", f"inj:{x.get('id')}", ("P", f"Some bad news out of {getattr(by[str(x['team_id'])], 'city', '') or tn(x['team_id'])}: {x['player_name']} is out long-term."), *rng.choice([[("C", "You feel for him. The games are the easy part. It's the gym by yourself that's hard."), ("P", "We hope to see him back soon.")], [("C", "That changes the plan for everybody. Somebody's minutes just doubled."), ("P", "And somebody in the minors is packing a bag.")]]))
    seen = 0
    for x in reversed(list(getattr(session, "storyline_events", None) or [])):
        if x.get("type") != "trade" or seen >= 5:
            continue
        mv = [m for m in ((x.get("execution") or {}).get("moved_assets") or []) if m.get("asset_type") == "player" and m.get("player_name")]
        if not mv or not tn(mv[0].get("acquiring_team_id")) or not tn(mv[0].get("source_team_id")):
            continue
        seen += 1
        m = max(mv, key=lambda q: _n(q.get("ovr")))
        add("around", f"trade:{x.get('trade_id')}", ("P", f"On the trade front, {m['player_name']} went from the {tn(m['source_team_id'])} to the {tn(m['acquiring_team_id'])}."), *rng.choice([[("C", "New sweater, new stall, and you still have the old team's bag."), ("P", "Good fit?"), ("C", "Ask me after he's played with them for a month. Everybody's a good fit at the press conference.")], [("C", "I got traded once. I found out from a guy at a gas station."), ("P", "You're making that up."), ("C", "He was very nice about it.")]]))
    for x in list(getattr(session, "storyline_wire", None) or [])[-30:]:
        k, n, t = str(x.get("type") or ""), str(x.get("player_name") or ""), tn(x.get("team_id"))
        if not n or not t:
            continue
        if k == "drama_good_deed":
            add("gossip", f"{k}:{n}", ("P", f"Nice story about {n} of the {t}. He bought new gear for a minor hockey team."), ("C", "There's a kid out there tonight in new skates who thinks that man hung the moon."), ("P", "He's not far off."))
        elif k == "drama_missed_flight":
            add("gossip", f"{k}:{n}", ("C", f"Did you hear {n} missed the {t} team flight?"), ("P", "Alarm clock?"), ("C", "He says the phone died. The phone always dies."), ("P", "Middle seat on the next one, I hope."))
        elif k == "drama_curfew":
            add("gossip", f"{k}:{n}", ("P", f"{n} got in a little hot water with the {t}. A late night before a game."), ("C", "The puck knows. You can fool the coach. You can't fool the puck."))
        elif k == "goofy_podcast":
            add("gossip", f"{k}:{n}", ("P", f"{n} of the {t} has himself a podcast now."), ("C", "Everybody has a podcast now."), ("P", "We don't."), ("C", "What do you think this is?"))
        elif k == "goofy_rookie_dinner":
            add("gossip", f"{k}:{n}", ("C", f"The {t} had their rookie dinner. {n} got stuck with the bill."), ("P", "How bad?"), ("C", "You ever see a grown man read a receipt twice?"))
    ga = getattr(session, "goofy_awards", None) or {}
    if ga:
        for x in ga[sorted(ga)[-1]]:
            if str(x.get("player_id")) in on:
                add("gossip", f"goofy:{x.get('award')}:{x.get('player_id')}", ("P", f"I have it on good authority that {x['player_name']} won an award in the room last year."), ("C", "Which one?"), ("P", f"{x['award']}. {str(x.get('why') or '').rstrip('.').capitalize()}."), ("C", "I never won anything that good."), topic=str(x["player_name"]).split(" ", 1)[-1])
    hist = list(getattr(session, "season_history", None) or [])
    if hist and tn(hist[-1].get("champion_id")):
        c = str(hist[-1]["champion_id"])
        add("around", f"champ:{c}:{hist[-1].get('season_year')}", ("P", f"The {tn(c)} are still the champions until somebody says otherwise."), ("C", "And everybody they play gives them their best game. That's the tax on it."), ("P", "Worth paying?"), ("C", "Every penny."))
    wjc = list(getattr(session, "wjc_history", None) or [])
    if wjc and (wjc[-1].get("mvp") or {}).get("name"):
        m = wjc[-1]["mvp"]
        add("around", f"wjc:{wjc[-1].get('year')}", ("C", f"Remember the name {m['name']}. Best player at the last World Juniors."), ("P", f"For {m.get('country_label') or 'his country'}."), ("C", "You watch these kids and think, I was never that good. And then you realise you were never that good at anything."))
    return out


def extend(calls: Dict[str, Dict[str, List[str]]]) -> None:
    en = calls.setdefault("en", {})
    for k in ("fill_oz", "fill_nz", "fill_dz"):
        en[k] = []
    for k, v in CALLS_EN.items():
        cur = en.setdefault(k, [])
        cur.extend(x for x in v if x not in cur)


def pregame(session: Any, home: Any, away: Any, home_id: str, away_id: str, data: Dict[str, Any], name, rng: random.Random, *,
            rivalry: str = "", series: str = "") -> Dict[str, List[Tuple[str, str]]]:
    """What the booth says over the opening show, scene by scene. `name(pid)` is the full name of a man."""
    H, A = _nick(home), _nick(away)
    city, arena = str(getattr(home, "city", "") or H), str((data.get("arena") or "")).strip()
    try:
        rows = {str(r.get("team_id")): r for r in session.standings.as_table_rows()}
    except Exception:
        rows = {}

    def rec(tid: str) -> str:
        r = rows.get(str(tid)) or {}
        w, l, o = _n(r.get("wins", r.get("w"))), _n(r.get("losses", r.get("l"))), _n(r.get("otl", r.get("ot_losses")))
        return f"{w}, {l} and {o}" if w + l + o >= 3 else ""

    def form(tid: str, T: str) -> str:
        t = str((rows.get(str(tid)) or {}).get("last_10") or "")
        w = _n(t.split("-")[0]) if "-" in t else -1
        return f"The {T} have won {w} of their last ten." if w >= 6 else f"The {T} have had a hard time of it, {w} wins in ten." if 0 <= w <= 3 else ""

    out: Dict[str, List[Tuple[str, str]]] = {}
    where = f"from {arena} in {city}" if arena else f"from {city}"
    out["arena"] = [("P", rng.choice([f"Good evening, everybody, and welcome to hockey! We're coming to you live {where}, the {H} and the {A}.",
                                      f"The lights are down, the building's full, and it's hockey night {where}! It's the {A} and the {H}.",
                                      f"Hello again, everyone. There is nowhere we'd rather be tonight than here. Live {where}, it's the {A}, visiting the {H}."]))]
    if series:
        out["arena"].append(("C", rng.choice([f"{series.rstrip('.')}. Every shift means something tonight.", f"{series.rstrip('.')}. I haven't sat down since lunch."])))
    elif rivalry:
        out["arena"].append(("C", rng.choice(["These two don't like each other, and I love everything about it.", "You can throw the records out. This one's personal."])))
    else:
        out["arena"].append(("C", rng.choice(["Look at this place. I've got chills, and I'm wearing two sweaters.", "I've done this a long time. The first minute still gets me.", "Listen to that. That's what winter is supposed to sound like."])))
    rh, ra = rec(home_id), rec(away_id)
    out["gateHome"] = [("P", f"And here come the {H}!" + (f" {rh} on the season." if rh else "")), ("C", form(home_id, H) or rng.choice(["That's a good-looking hockey team when it gets rolling.", "They'll want the first ten minutes. Get this crowd into it, and never let it out."]))]
    out["gateAway"] = [("P", f"The visitors, the {A}." + (f" They come in {ra}." if ra else "")), ("C", form(away_id, A) or rng.choice(["Quiet the building down. That's job number one on the road.", "They've had a day to rest, and they look like it. Good jump."]))]
    out["warm"] = [("P", rng.choice(["Warm-ups. Forty men, thirty pucks, and nobody ever runs into anybody.", "Both teams on the ice now, getting a feel for it."])),
                   ("C", rng.choice(["Watch the goalies here. I don't care what they stop. I care if they look bored. Bored is good.", "You learn a lot in warm-ups. Who's laughing, who's stretching the same leg for the third time.", "This is my favourite part of the night. No mistakes yet."]))]
    for side, tm in (("home", home), ("away", away)):
        T = _nick(tm)
        L = (data.get("leaders") or {}).get(side) or {}
        if L.get("player_id"):
            nm = name(L["player_id"])
            last = nm.split(" ", 1)[-1]
            out[f"star:{L['player_id']}"] = [("P", rng.choice([f"{nm}, the man who makes the {T} go. {L['g']} goals, {L['a']} assists.", f"Keep an eye on {nm}. {L['pts']} points to lead the {T}."])),
                                             ("C", rng.choice([f"Give {last} the middle of the ice and it's over.", f"You don't stop {last}. You make him go the long way around.", f"He's got the puck on a string, {last}."]))]
        G = (data.get("goalies") or {}).get(side) or {}
        if G.get("player_id"):
            nm = name(G["player_id"])
            last = nm.split(" ", 1)[-1]
            out[f"star:{G['player_id']}"] = [("P", (f"{nm} gets the start for the {T}." + (f" {G['w']} wins, a {G['sv']} save percentage." if _n(G.get("gp")) >= 3 and G.get("sv") else ""))),
                                             ("C", rng.choice([f"Make {last} move side to side. That's the book on every goalie, and it's a short book.", "Best penalty killer on any team is the fella in the pads.", f"If {last} sees it, {last} stops it. So get in his eyes."]))]
    def five(side: str) -> str:
        X = (data.get("lines") or {}).get(side) or {}
        ids = list((X.get("F") or [[]])[0]) + list((X.get("D") or [[]])[0])
        ns = [name(i) for i in ids if name(i)]
        return ", ".join(ns[:-1]) + " and " + ns[-1] if len(ns) >= 3 else ""
    fh, fa = five("home"), five("away")
    if fa:
        out["lineAway"] = [("PA", f"Starting for the {A}: {fa}. In goal, {name(((data.get('goalies') or {}).get('away') or {}).get('player_id'))}.")]
    if fh:
        out["lineHome"] = [("PA", f"And now, your {city} {H}! {fh}! In goal, {name(((data.get('goalies') or {}).get('home') or {}).get('player_id'))}!")]
    out["ready"] = [("P", rng.choice(["That's enough talk. Let's play some hockey!", "The puck's about to drop. Buckle up!", "Here we go. Sixty minutes, and somebody goes home happy."]))]
    return out


def interlude(kind: str, home: Any, away: Any, rng: random.Random) -> List[Tuple[str, str]]:
    """The booth when something happens that is not in the rule book."""
    H = _nick(home)
    if kind == "glass_broken":
        return [("P", rng.choice(["Oh! The glass! It just exploded! There are pieces all over the ice!", "Whoa! That whole pane just came down! Everybody in the front row is wearing it!"])),
                ("C", rng.choice(["In all my years, that sound still gets me. Like somebody dropped a chandelier.", "Somebody down there paid a lot of money for that seat, and now they've got a souvenir."])),
                ("P", "The crew's out with the shovels and a new pane. This'll take a few minutes, so both benches get a rest."),
                ("C", rng.choice([f"And that's a break nobody asked for. Whoever had the momentum just lost it. We start over.", "This is a coach's gift. Whatever was building out there, it's gone now. Clean slate."]))]
    return [("P", "Now hold on, hold on. We have got somebody on the ice who is not on either roster!"),
            ("C", rng.choice(["He's wearing sneakers! Sneakers! Oh, this is not going to go well for him.", "Look at the edge work! There isn't any!"])),
            ("P", "Security's giving chase. He goes left, he goes right, he's got more moves than some of the power plays I've seen tonight!"),
            ("P", "And down he goes! They've got him! Two minutes for too many men, and a long night after that!"),
            ("C", f"The {H} should get his number. He had speed through the neutral zone.")]


CALLS_EN.update({
    "fb_dirty": ["Oh! {player} absolutely runs {rival}! And here they come!", "{player} buries {rival} from behind! That's a dirty hit, and somebody is going to answer for it!",
                 "{rival} gets drilled by {player}! He never saw it! The gloves are coming off!"],
    "fb_landed": ["A big right hand by {player}!", "Oh, {player} connects!", "{player} is throwing bombs!", "{player} catches him flush!"],
    "fb_down": ["And {player} takes him down! What a scrap!", "{rival} goes down! {player} wins that one!", "Down goes {rival}! And the linesmen jump in!"],
    "fb_tie": ["And they've had enough. The linesmen get in between {player} and {rival}.", "Neither man goes down! {player} and {rival}, a dead even scrap!"],
    "fb_brawl": ["And now everybody's got a partner! It's a line brawl!", "Oh my goodness, all ten of them are going! Gloves and sticks everywhere!", "It's bedlam! Fights all over the ice! We have a full line brawl!"],
    "fb_brawl_on": ["And they're still going! The linesmen don't know where to start!", "They break up one, and two more start up! This building is on its feet!",
                    "There's equipment all over the ice! This is old time hockey!", "Nobody wants to let go! These two teams do not like each other!"],
    "fb_goalie_fight": ["Wait a minute! The goalies! The goalies are going at it at center ice!", "Oh, would you look at this! Both goaltenders have dropped their gloves! You may never see this again!"]})
REACT_EN = {
    "cr_fight": ["He stood up for a teammate. That room will love him for it.", "Watch both benches. Every stick is tapping. That can change a hockey game.", "He got his money's worth there. Good, honest fight.",
                 "You can feel the temperature in this building go up."],
    "cr_brawl": ["This has been building all night, all season, really. You could see it coming.", "I count ten men without gloves. The equipment managers are going to be busy.",
                 "Grab a partner and hang on. That's all you can do in one of these."]}
for _k, _v in REACT_EN.items():
    CALLS_EN.setdefault(_k, []).extend(_v)
CALLS_EN.setdefault("ref_way", []).extend([
    "Oh, it hits the referee! {player} loses it!", "{player} runs right into the referee! And the puck's loose!",
    "The official couldn't get out of the way! {player} coughs it up!"])


def break_open(home: Any, away: Any, period: int, gh: int, ga: int, sh: int, sa: int, rng: random.Random) -> List[Tuple[str, str]]:
    """How the crew opens an intermission: the score, who carried it, what has to change."""
    H, A = _nick(home), _nick(away)
    nth = {1: "one", 2: "two", 3: "three"}.get(period, "regulation")
    up, dn = (H, A) if gh > ga else (A, H)
    hi, lo = max(gh, ga), min(gh, ga)
    if hi == lo:
        out = [("P", rng.choice([f"So we're through {nth}, and it's all square, {hi} to {lo}.", f"{nth.capitalize()} period{'s' if period > 1 else ''} in the books, and nothing between them. {hi} to {lo}."])),
               ("C", rng.choice(["That's a coin flip right now. One mistake wins this.", "Both coaches are going to say the same thing in there. Keep it simple, get it deep."]))]
    elif hi - lo >= 3:
        out = [("P", f"Welcome back to the booth. The {up} are running away with it, {hi} to {lo} after {nth}."),
               ("C", rng.choice([f"If I'm the {dn}, I don't throw a chair, I throw out the game plan.", f"There's going to be some paint coming off the walls in the {dn} room."]))]
    else:
        out = [("P", rng.choice([f"After {nth}, it's the {up} on top, {hi} to {lo}.", f"The {up} take a {hi} to {lo} lead to the room."])),
               ("C", rng.choice([f"The {dn} are one good shift away. That's all this is.", f"It's a good lead, not a safe one. Ask anybody who's ever coached."]))]
    if sh + sa >= 8:
        T, x, y = (H, sh, sa) if sh > sa else (A, sa, sh)
        if x - y >= 6:
            out += [("P", f"Shots on goal, {x} to {y} for the {T}."), ("C", rng.choice([f"That's not a hockey game, that's target practice. The {T} are living in there.", "Somebody buy that goalie dinner."]))]
        else:
            out += [("P", f"Shots are {x} to {y}. That's about how it has looked, too."), ("C", "Back and forth. If you bought a ticket tonight, you're getting your money's worth.")]
    return out
