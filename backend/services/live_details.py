"""Four hundred and fifty small things that happen in real NHL games, each one tied to the moment it happens.

They are for the eye only. A detail never moves a player the simulation is using, never touches the score, the shots, the clock
or anybody's numbers. Each entry is  ACT | LINE  under a heading  @when[?conditions] who.

ACT is one or more of these, joined by "+":
  a pose name from live_moves (COMPLAIN, HUG ...)   the man does it for a second or two, if he is not busy with the puck
  say:TEXT      a word over his head                bench:TEXT   his bench shouts it
  prop:KIND     something lands on the ice          crowd:KIND   stand, boo, towels, lights, signs, wave, hush
  ref:TEXT      the referee nearest the play says it   snow / spark   ice off his skates, a flash off iron
LINE: {w} the man, {v} the other man, {t} his club, {o} the other club."""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

BOOK = """
@miss shooter
COMPLAIN|{w} looks up at the roof. He had the whole net
HEAD_DOWN|{w} bangs his stick on the ice after missing
say:OFF THE GLASS|{w} picks the corner of the glass instead of the corner of the net
TIRED|{w} bends over his stick. That was the end of a long shift
COMPLAIN+say:IT ROLLED|{w} points at the ice. The puck was on its edge
HEAD_DOWN+say:OHHH|{w} slides on one knee past the net, head back
prop:stick|{w} snaps his stick on the shot. The blade goes further than the puck
say:FANNED IT|{w} gets only half of it
COMPLAIN+say:TIP?|{w} says it was tipped on the way through
CALL+say:AGAIN|{w} wants the same pass again
HEAD_DOWN|{w} checks the curve of his blade as if it lied to him
say:TOO HIGH|{w} opens the blade too much and it sails
@miss?late shooter
HEAD_DOWN+crowd:hush|The whole rink breathes out as {w} misses
COMPLAIN+bench:SO CLOSE|The {t} bench jumps, then sits back down
@post shooter
COMPLAIN+crowd:stand|{w} hears the iron ring and puts both hands on his head
spark+say:PING|You can hear that one in the parking lot
HEAD_DOWN|{w} looks back at the post all the way to the bench
bench:IT'S IN?|The {t} bench has its arms up. It was only iron
@save goalie
G_SHOW|{w} holds the glove up a second longer than he needs to
G_LOOK|{w} looks through traffic, finds it late and still gets a pad there
G_SQUARE|{w} taps both posts to know where he is
say:MINE|{w} shouts for everybody to clear his eyes
G_KNEE_UP|{w} kicks his toe on the post and resets
say:SCREEN|{w} yells at his own defenceman to get out of the way
G_LOOK+say:WHERE|{w} spins around. It was under him the whole time
G_SHOW+crowd:stand|{w} snatches it out of the air and the building stands
snow|{w} pushes across so hard he digs a line in the paint
say:GOT IT|{w} swallows it with no rebound at all
G_KNEE_UP+say:STRAP|{w} has a pad strap come loose and fixes it with his blocker
G_SQUARE|{w} shuffles out to the top of the paint to take away the angle
say:HOT GLOVE|{w} is tracking everything tonight
G_LOOK|{w} loses his stick and makes the stop with a blocker and hope
prop:stick|{w} drops his stick making that one and plays on without it
prop:mask|{w} takes one off the mask. The mask is still ringing
@save shooter
HEAD_DOWN|{w} was already lifting his arms
COMPLAIN+say:HOW?|{w} asks the goalie how he got there
say:ROBBED|{w} shakes his head and smiles at {v}
HEAD_DOWN+bench:GOOD LOOK|The {t} bench taps the boards for {w}
COMPLAIN|{w} looks up at the replay on the big screen
say:FIVE HOLE|{w} saw a gap between the pads. It closed
@freeze goalie
G_KNEE_UP+prop:bottle|{w} takes the bottle off the top of the net and squirts his face
G_SQUARE|{w} scrapes the snow out of his crease with his skates
G_LOOK|{w} lifts his mask and wipes his eyes
say:GOOD BOX|{w} thanks his defenceman for clearing the front
G_KNEE_UP|{w} stretches one leg out, then the other
G_SQUARE|{w} skates to the corner and back. It is a habit
say:TIME?|{w} asks the referee how long is left
G_LOOK|{w} talks to his posts. He has done it since junior
prop:bottle|{w} spits water in the air and watches the drops. It keeps his eyes sharp
G_KNEE_UP|{w} has a broken skate lace and waves to the bench
say:STRAP|The trainer runs out to tape a pad strap for {w}
G_SQUARE|{w} knocks the net back onto its pegs with his hip
say:WATCH THE STICK|{w} tells {v} what he thinks about the stick in his mask
G_LOOK|{w} follows the replay on the big screen and nods
@freeze any
SHOVE+say:HEY|{w} gives {v} a shove after the whistle
SHOVE+say:THAT'S MY GOALIE|{w} does not like how close {v} got to his goalie
say:SNOW|{w} sprays the goalie with ice and gets an earful
SHOVE+HELD_BACK|{w} and {v} grab hold of each other. A linesman gets between them
prop:glove|{w} gives {v} a face wash and leaves a glove behind
SHOVE+ref:LAST WARNING|The referee tells {w} and {v} he is watching
F_CROSS|{w} leans a stick into {v}'s back when nobody is looking
say:WHAT?|{w} plays innocent
SHOVE|{w} pins {v} in a headlock until the linesman taps him
say:NICE VISOR|{w} has a joke for {v}. {v} does not laugh
HEAD_DOWN|{w} looks for his mouthguard in the snow
prop:mouthguard|{w} loses his mouthguard and picks it up with his glove. It goes back in
SHOVE|Everybody finds a partner in front of the net. Nobody throws one
say:SORRY|{w} pats {v} on the pads. It was an accident
HUG|{w} helps {v} up. No hard feelings
@freeze linesman
say:LET'S GO|The linesman digs the puck out from under the pile
say:BREAK IT UP|Two linesmen peel the pile apart, one jersey at a time
say:PUCK'S FROZEN|A linesman swaps the puck. The old one had gone warm and started to bounce
say:NET'S OFF|The linesman pushes the net back onto its pegs
@block blocker
TIRED|{w} limps for a few strides after eating that one
HEAD_DOWN+bench:WAY TO GO|The whole {t} bench bangs its sticks for {w}
GET_UP|{w} takes it off the ankle and gets up slowly
TIRED+say:OWW|{w} shakes his hand. It caught him on the glove
HEAD_DOWN|{w} checks that all his fingers still work
say:MINE ALL DAY|{w} went down like a goalie for that one
TIRED|{w} hops on one leg back to the play
prop:stick|{w} has his stick shot out of his hands
bench:ATTA BOY|{w} gets a tap from everybody on the {t} bench
HEAD_DOWN|{w} takes it in the shoulder pad and never blinks
@block shooter
HEAD_DOWN+say:LANE|{w} never had a lane there
COMPLAIN|{w} looks for somebody to pass to. Too late now
say:AGAIN?|That is another one of {w}'s shots that never reached the net
@hit hitter
say:FINISH|{w} finishes his check and lets him know about it
say:HELLO|{w} arrives at the same time as the puck
SHOVE|{w} gives him one more for the road
bench:YEAH!|The {t} bench loves that hit
say:HEADS UP|{w} caught him looking at his feet
crowd:stand|The fans at the glass bang back at {w}
prop:helmet|{w} knocks a helmet loose
snow|{w} stops on a dime and sends ice over the boards
say:ALL DAY|{w} says there is more where that came from
SHOVE+say:CLEAN|{w} tells the bench it was shoulder to shoulder
@hit victim
GET_UP|{w} gets up and counts his teeth
COMPLAIN+say:REF!|{w} wants a call for that
GET_UP+prop:stick|{w} has to find his stick first
HEAD_DOWN|{w} fixes his helmet and gets back in the play
say:BIG MAN|{w} has something to say about it
prop:glove|{w} leaves a glove at the scene
GET_UP|{w} skates it off with one hand on his ribs
TIRED|{w} goes straight to the bench for some smelling salts
say:NICE ONE|{w} gives him a nod. It was a clean hit
prop:mouthguard|{w}'s mouthguard is somewhere near the blue line
@hit crowd
crowd:stand|Coffee goes everywhere in the front row
crowd:signs|A kid at the glass holds up a sign: HIT SOMEBODY
crowd:stand|The glass is still moving
@faceoff any
say:MY DRAW|{w} tells his winger exactly where it is going
CALL|{w} points his defenceman two feet to the left
ref:DOWN|The linesman makes {w} put his blade down first
say:HE'S CHEATING|{w} says {v} moves early every time
ref:LAST ONE|The linesman warns {w}. Once more and he is out of the circle
SHOVE|{w} and {v} wrestle for position on the edge of the circle
say:TIE HIM UP|{w} never went for the puck. He went for the man
HEAD_DOWN|{w} chokes down on his stick. Hands low, blade first
CALL+say:SWITCH|{w} changes sides of the circle to get on his strong side
say:WHICH HAND?|{w} looks at how {v} holds his stick and changes his grip
ref:BAD DROP|The linesman blows it down and drops it again
HEAD_DOWN|{w} cleans the snow off the dot with his skate
say:I'M GOING LEFT|{w} tries to sell {v} a story before the drop
CALL|{w} taps the ice twice. It is a set play
SHOVE|{w} holds {v}'s stick until the puck is gone
bench:WIN IT|{w} hears his whole bench
ref:HANDS OFF|The linesman tells {w} not to bat it with his glove
@faceoff?late any
CALL+say:NO GOALS|{w} pulls everybody in close before the draw
bench:BIG DRAW|{w} goes out only to win this faceoff and come off
@offside any
COMPLAIN|{w} holds his hands out at the linesman
say:MY BAD|{w} raises a hand to his linemates. He went early
HEAD_DOWN|{w} dragged his back skate and it was not enough
say:WAIT FOR ME|{w} tells {v} to slow down at the line
COMPLAIN+ref:BY A FOOT|The linesman shows {w} how far it was
bench:STAY ONSIDE|{w} hears about it from the {t} bench
SHOVE|{w} shoots it in after the whistle and {v} does not like it
say:HE HELD ME UP|{w} says he was held at the line
snow|{w} tried to stay on with one toe on the blue paint
TIRED|{w} drifts back slowly. He gets some air out of it at least
@offside linesman
say:HE WAS OFF|The linesman explains it to both captains
say:GOOD EYE|A linesman gets a word from his partner for that one
@icing any
TIRED|{w} cannot change. You can see his chest going
TIRED+bench:HANG ON|{w} leans on his knees. There is no way off
COMPLAIN+say:HE TIPPED IT|{w} swears somebody touched it
HEAD_DOWN|{w} adjusts his shin pads. Slowly. Very slowly
say:MY SKATE|{w} finds a problem with his lace. The referee is not buying it
TIRED+ref:LET'S GO|{w} is told to hurry up to the dot
say:LONG WAY BACK|{w} skates all the way back the slowest way he knows
HEAD_DOWN|{w} drinks from somebody's bottle over the boards
bench:NO CHANGE|The {o} coach sends out fresh legs against tired ones
SHOVE|{w} and {v} race for it to the last inch, then lean on each other
@icing linesman
say:HE WON THE RACE|The linesman had it even at the dots, and gives it to the defender
say:NO TOUCH|The linesman's arm comes down. Icing
@out crowd
crowd:stand|A fan catches it one-handed without spilling a drop
crowd:stand|A dad gives the puck to the kid next to him
crowd:signs|A kid presses the new puck against the glass to show everybody
crowd:hush|Everybody turns to check on row six. Thumbs up
crowd:stand|It hits the netting and drops on somebody's popcorn
crowd:stand|Two fans fight over it, then shake hands
crowd:hush|An usher runs down the stairs to look after a fan
@out any
say:MY BAD|{w} waves an apology to the seats
COMPLAIN|{w} says it hit the glass on the way
HEAD_DOWN|{w} asks for a new puck and tests it on his blade
say:SOUVENIR|{w} flips another one over the glass for a kid
COMPLAIN+say:DELAY!|{w} wants two minutes for that. The referee says it was tipped
snow|{w} glides past the bench for a drink
@penalty any
COMPLAIN+say:ME?|{w} cannot believe the call
HEAD_DOWN|{w} goes straight to the box. He knows
say:HE FELL|{w} tells the referee {v} went down on his own
COMPLAIN+bench:COME ON!|The {t} coach has his arms out wide
say:GOOD CALL|{w} does not even argue
prop:stick|{w} slams the penalty box door hard enough to shake the glass
HEAD_DOWN|{w} sits down and pulls a towel over his head
say:WORTH IT|{w} says he would do it again
COMPLAIN+say:LAST TIME TOO|{w} reminds the referee of the one he missed
CALL|The captain skates over for an explanation
ref:HE HAD HIS STICK|The referee shows {w} exactly what he did
bench:KILL IT|Somebody on the {t} bench is already picking the penalty killers
HEAD_DOWN|{w} looks up at the clock. Two minutes is long from in there
@penalty victim
say:THANKS|{w} winks at the man in the box
GET_UP|{w} takes a second on one knee before he gets up
HEAD_DOWN|{w} shows the referee the cut on his lip
bench:PP TIME|{w} gets a pat on the helmet for drawing it
say:SELL IT|{w} may have helped that call along a little
@penalty crowd
crowd:stand|A fan by the box has a lot of advice for him
crowd:signs|A sign goes up by the penalty box: NICE STICK
crowd:boo|The building lets the referee have it
@penalty_end any
snow|{w} flies out of the box and looks for a breakaway pass
CALL+say:HEY!|{w} bangs his stick the second the door opens
HEAD_DOWN|{w} looks up at the clock and starts to breathe again
bench:GREAT KILL|The {t} bench is up on its feet
crowd:stand|The crowd counts down the last five seconds of the penalty
say:NEVER AGAIN|{w} thanks his penalty killers on the way by
snow|{w} is out of the box with fresh legs and a point to prove
@goal scorer
CALL+say:YOU!|{w} points straight at the man who passed it
FIST_PUMP|{w} pumps the fist once. He makes it look normal
KNEE_SLIDE+crowd:stand|{w} goes down on one knee and slides to the wall
GLASS_JUMP|{w} jumps into the glass in front of his own fans
HUG|{w} gets buried in the corner by all four of them
say:DAD!|{w} points up to a seat in the third row
HEAD_DOWN|{w} drops his head and laughs. He meant to pass
ARMS_UP|{w} rides his stick for a few strides
say:FOR YOU|{w} looks up at the roof and touches his heart
FIST_PUMP|{w} skates the whole bench and gets a glove from everyone
say:FINALLY|{w} looks like he put down a heavy bag
CALL|{w} fishes the puck out of the net and hands it to the bench
KNEE_SLIDE+say:BOOM|{w} blows on his glove like it is hot
HUG+say:LOVE YOU|{w} grabs his goalie at the end of the bench
FIST_PUMP|{w} cups a hand to his ear
ARMS_UP|{w} bows to the crowd
@goal?ht scorer
prop:hats+crowd:stand|HATS! That is three for {w}
prop:hats|The ice crew brings out two bins for all the hats
prop:hats+bench:HATTY|A teammate skates over and puts one of the hats on {w}
@goal?away scorer
say:SHHH|{w} puts a finger to his lips. The building goes quiet
crowd:hush|You can hear the {t} bench from the top row
crowd:boo|The home crowd wants it back
@goal?home scorer
crowd:towels|Towels everywhere. {w} did that
crowd:lights|The horn goes, the lights go, and {w} points at the roof
crowd:wave|Strangers are hugging in the upper deck
prop:rat|Somebody throws a plastic rat on the ice for {w}
prop:octopus|An octopus lands at centre. The crew has a shovel ready
crowd:signs|A kid holds up a sign with {w}'s name on it. Good timing
@goal?rookie scorer
CALL+bench:KEEP THE PUCK|A veteran digs out the puck for the kid
HUG+say:GET USED TO IT|{w} cannot stop smiling. The kid can play
@goal?vet scorer
HUG+bench:OLD MAN!|{w} gets the business from the young guys on the bench
FIST_PUMP|{w} has been doing this since some of his teammates were in school
@goal?pp any
bench:PP GOAL|The power-play coach bumps fists with everybody in reach
@goal?sh any
bench:SHORTY|A shorthanded goal. The {t} bench cannot believe it
@goal?late scorer
KNEE_SLIDE+crowd:stand|{w} throws his gloves up. There is hardly any time left
@goal_against goalie
G_LOOK|{w} takes a long drink and looks at nobody
prop:bottle|{w}'s water bottle pops off the top of the net. It was that hard
prop:stick|{w} breaks his stick over the post
G_SQUARE|{w} fishes the puck out and clears it away hard
COMPLAIN+say:SCREEN!|{w} tells the referee he never saw it
G_LOOK|{w} looks up at the replay and shakes his mask
say:NEXT ONE|{w} taps himself on the mask. Next one
G_KNEE_UP|{w} stays down on both knees for a moment
COMPLAIN+say:HE HIT ME|{w} says somebody bumped him
SHOVE|A defenceman taps {w} on the pads. That one was not his fault
bench:SHAKE IT OFF|The {t} bench calls out to {w}
@goal_against?up3 goalie
G_LOOK+bench:YOU GOOD?|The {t} goalie coach has a hand on his headset
@goal_against any
prop:stick|{w} breaks his stick on the crossbar on the way back
HEAD_DOWN|{w} taps his chest. That was his man
SHOVE+say:WHERE WERE YOU|{w} and a teammate talk about who had whom
bench:SIT DOWN|{w}'s line may not see the ice for a while
HEAD_DOWN|{w} stares at the ice all the way to centre
@goal bench
bench:LET'S GO!|The {t} assistant coach nearly falls off the bench
bench:ONE MORE|The {t} coach does not smile. He writes something down
bench:HOW ABOUT IT|Every man on the {t} bench gets a glove
@goal pa
crowd:stand|The horn guy leans on the button for an extra second
crowd:stand|The goal light is still spinning. The judge likes his job
@period_start any
snow|{w} takes two hard laps to wake his legs up
say:HAVE FUN|{w} says the same thing to every teammate on the way out
HEAD_DOWN|{w} is the last man out. He is always the last man out
CALL|{w} taps every pad on the bench in the same order
snow|{w} jumps over the line at the gate. He never steps on it
@period_start goalie
G_SQUARE|{w} roughs up his crease from post to post
G_KNEE_UP|{w} taps the left post, the right post, then the bar
G_LOOK|{w} puts a fresh bottle on top of the net
G_SQUARE|{w} skates out to the blue line alone and turns back
@period_start crowd
crowd:lights|Phones light up all around the rink
crowd:signs|A birthday sign goes up behind the net
crowd:wave|Half the seats are still empty. The line for hot dogs is long
crowd:stand|The drums start in the corner
crowd:signs|A sign at the glass: I DROVE NINE HOURS FOR THIS
@period_start linesman
say:NETS ARE GOOD|The officials check both nets for holes
say:TESTING|The referee checks his microphone and his whistle
@period_end any
HEAD_DOWN|{w} is first down the tunnel. He wants to look at video
say:SEE YOU IN 18|{w} has a last word for {v} on the way off
SHOVE+HELD_BACK|{w} and {v} keep talking after the horn. The linesmen walk them off
prop:puck|{w} flips a puck to a kid by the tunnel
CALL|{w} stops for the TV interview with a towel around his neck
TIRED|{w} is the last one off, with ice bags waiting
@period_end coach
bench:TWO WORDS|The {t} coach stops the captain for a quick word
bench:VIDEO|An assistant coach is already running to the video room
@fight any
prop:glove|There are gloves, sticks and an elbow pad all over the ice
bench:LET'S GO!|Both benches are banging on the boards
prop:helmet|He takes off his own helmet first. It is only fair
prop:jersey|A sweater comes right over his head
crowd:stand|Not one person in the building is sitting
@fight_end any
FIST_PUMP|{w} waves his arms to get the crowd going
HEAD_DOWN|{w} looks at his knuckles on the way to the box
say:GOOD FIGHT|{w} gives {v} a tap on the back when it is over
prop:elbow|The linesman carries a pile of gear to the penalty box
say:STITCHES|{w} goes down the tunnel for repairs
bench:ATTA BOY|Everybody on the {t} bench taps his stick for {w}
@shift any
snow|{w} jumps over the boards before the other man is off
TIRED|{w} was out there for over a minute. He is out of gas
prop:bottle|{w} grabs the wrong bottle and makes a face
say:NEW STICK|{w} yells for the equipment man
HEAD_DOWN|{w} looks at his last shift on a tablet
bench:SHORT SHIFTS|The {t} coach claps his hands twice
say:CHANGE!|{w} shouts for a change from the far side
bench:NEXT LINE UP|The {t} coach taps the next three on the shoulder
prop:stick|{w} comes back with a stick that is not his
HEAD_DOWN|{w} gets his skate blade changed on the bench in nine seconds
bench:SMELLING SALTS|The salts go down the {t} bench. Everybody jumps
say:WHO'S UP?|{w} asks three times who he is on with
HEAD_DOWN|The trainer tapes {w}'s wrist without looking up
TIRED|{w} drops his mouthguard, chews on it and nods
bench:DOOR!|Nobody opened the bench door for {w}
say:HE'S HURT?|{w} asks about a teammate who went down the tunnel
@shift coach
bench:WHERE'S MY D?|The {t} coach counts heads twice
bench:GET PUCKS DEEP|The {t} coach draws it up on the board
bench:MATCH THEM|The {t} bench waits to see who comes over the boards first
bench:TIMEOUT?|The {t} coach thinks about his timeout and keeps it
bench:TALK!|The {t} coach wants to hear some voices out there
bench:GUM|The {t} coach is on his fifth piece of gum
bench:LOOK UP|An assistant coach points at the big screen
bench:NICE SHIFT|The fourth line gets a tap from the {t} coach
@shift crowd
crowd:wave|The wave starts in section 112 and dies in section 115
crowd:signs|A fan is dressed as the trophy. It must be warm in there
crowd:lights|The kiss cam finds a couple who do not know each other
crowd:signs|Two brothers in different sweaters are not speaking
crowd:stand|The mascot bangs a drum on the stairs
crowd:signs|A baby with ear protectors sleeps through all of it
crowd:towels|Someone has started the towels in the upper deck
crowd:stand|A shirt cannon goes off. Row twenty gets it
@away_play D
CALL|{w} calls for it at the far point
say:TIME|{w} tells his partner he has time
say:WHEEL|{w} yells for his partner to skate it behind the net
CALL+say:REVERSE|{w} wants it back the other way
SHOVE|{w} leans on {v} in front of his net
say:MAN ON|{w} warns his partner. Somebody is coming
CALL|{w} pinches down the wall and hopes a winger covers for him
say:I GOT HIM|{w} points at {v}. That is his man
BOX_OUT|{w} boxes {v} out so his goalie can see
STICK_LIFT|{w} lifts {v}'s stick a second before the puck arrives
LANE_STICK|{w} has his stick flat on the ice, right in the lane
say:UP UP UP|{w} tells his forwards to leave the zone
CALL|{w} holds the line with the toe of his skate
@away_play F
CALL|{w} bangs his stick on the ice. He is wide open
SCREEN|{w} sets up shop in front and takes a stick in the back for it
say:HERE|{w} is all alone on the far side
SHOVE|{w} fights through {v} to get to the net
CALL+say:BACK DOOR|{w} sneaks behind everybody
ONE_T_READY|{w} is down on one knee with his stick cocked
say:HIGH HIGH|{w} wants it up to the point
STICK_LIFT|{w} strips {v} from behind on the backcheck
snow|{w} stops hard to get open. His man keeps going
say:DROP|{w} trails the play and calls for the drop pass
TIRED|{w} cheats up the ice a little. Coach saw it
CALL+say:MIDDLE|{w} cuts through the middle with his head up
SHOVE|{w} holds {v} up just long enough
@away_play goalie
G_SQUARE|{w} comes out to the hash marks when the play is far away
G_LOOK|{w} points out who is open in front of him
say:SCREEN LEFT|{w} calls out the traffic
G_KNEE_UP|{w} has a drink while the play is at the other end
G_SQUARE|{w} shuffles to stay warm. He has not seen a shot in a while
say:SHORT SIDE|{w} tells his defence which side is his
@pp any
CALL+say:SEAM|{w} wants the pass right through the box
ONE_T_READY|{w} is waiting in his office at the left circle
say:MOVE IT|{w} wants the puck to move faster than the penalty killers
SCREEN|{w} stands where the goalie least wants him
bench:DROP PASS|The {t} bench calls for the drop on the way in
CALL|{w} moves to the bumper spot in the middle
say:SHOOT!|The whole building tells {w} to shoot
say:HALF WALL|{w} sets up on the wall and waits for the lane to open
@pk any
LANE_STICK|{w} gets his stick in the passing lane
say:BOX|{w} pulls the box in tighter
TIRED|{w} has been out for the whole penalty
say:ICE IT|{w} hears it from the bench. Shorthanded, he is allowed to
STAND_BLOCK|{w} gets big in the shooting lane
bench:TEN SECONDS|The {t} bench counts it down for the penalty killers
SHOVE|{w} ties up {v} and lets the clock run
@late any
crowd:stand|Nobody is sitting down now
bench:PULL HIM?|The {t} goalie looks to the bench. Not yet
say:NO ICING|{w} reminds everybody not to ice it
TIRED|{w} has one more shift in him
bench:STAY CALM|The {t} coach holds two hands out flat
crowd:signs|A fan cannot look. He has the program over his eyes
CALL|{w} wants to be on the ice for this
say:CLOCK|{w} points up at the time
crowd:hush|You could hear a skate lace drop
@late?up3 crowd
crowd:wave|People start for the parking lot
crowd:lights|The crowd has turned its phone lights on. This one is over
crowd:stand|The home fans sing the last two minutes away
@empty any
bench:SIX OUT|The {t} net is empty. Everybody goes
CALL|{w} looks at the empty net from two hundred feet and thinks about it
say:DON'T ICE IT|{w} hears it from his own bench
@timeout any
bench:BREATHE|The {t} coach draws one play and says it twice
prop:bottle|Six bottles go around in ten seconds
HEAD_DOWN|{w} gets a towel for his visor
say:ONE SHOT|{w} does all the talking in the timeout
@tv crowd
crowd:stand|The ice crew comes out with shovels for the TV break
crowd:signs|A kid makes it on the big screen and dances like nobody can stop him
crowd:lights|A veteran is honoured on the big screen. Everybody gets up
crowd:wave|A fan shoots from centre for a car. He hits the corner boards
crowd:stand|The mascot loses a race to a six-year-old
crowd:signs|Someone proposes on the big screen. The answer is yes
crowd:towels|The shirt cannon is back
@tv crew
prop:snow|The crew scrapes the snow out of both creases
say:NEW PEG|A crew member drills the net peg back in
prop:tape|Someone sweeps a strip of tape off the ice
say:SOFT ICE|The crew fills a hole by the blue line with snow and water
@tv any
say:HOW'S THE FAMILY|{w} and {v} have a friendly chat at centre
HEAD_DOWN|{w} re-tapes his blade on the bench, heel to toe
say:SAME PLAY|{w} shows his line something with his glove
snow|{w} does three laps to keep his legs loose
@review ref
say:HEADSET|The referee puts the headset on and turns his back to the benches
say:UPHELD?|Both captains wait by the scorer's table
say:ONE MORE ANGLE|The referee asks for the shot from above the net
@review crowd
crowd:stand|The whole building watches the same three seconds on the big screen
crowd:boo|The crowd has already made up its mind
@review bench
bench:LOOK AT IT|The {t} video coach holds up two fingers
@refmiss any
COMPLAIN+say:COME ON|{w} chases the referee half the length of the ice
COMPLAIN+bench:ARE YOU KIDDING|The {t} coach stands on the bench
say:EVEN IT UP|{w} tells the referee he owes them one
HEAD_DOWN|{w} shows the referee a broken stick as proof
ref:I SAW IT|The referee tells {w} he saw it and let it go
crowd:boo|Everybody in the building saw that except one
@shot_general any
prop:stick|{w}'s stick snaps in half on the shot. The bench hands him a new one
prop:puck|A chunk comes off the puck. The linesman will swap it at the whistle
say:NICE PASS|{w} taps his stick for the man who set him up
prop:blade|{w} has a skate blade come loose and signals to the bench
bench:SHOOT MORE|The {t} coach likes that one even if it stayed out
HEAD_DOWN|{w} has a buckle loose on his helmet and holds it on with one hand
prop:helmet|{w}'s helmet pops off in the follow-through. He puts it straight back on, as the rule says
say:TRAFFIC|{w} says there were six legs in front of him
prop:glove|{w} plays on with one glove
snow|{w} stops at the net and gives the goalie a little snow
@ot any
crowd:stand|Three on three. There is ice everywhere
say:DON'T FORCE IT|{w} turns back and starts over
TIRED|{w} is dead on his feet and cannot get off
CALL|{w} is behind everybody and waving
bench:POSSESSION|The {t} coach says it again: keep the puck
@final any
HUG|{w} bumps helmets with his goalie
prop:stick|{w} hands his stick to a kid over the glass
CALL|{w} salutes the upper deck
HEAD_DOWN|{w} goes straight down the tunnel
SHOVE+say:SEE YOU NEXT TIME|{w} and {v} have one last talk
@post crowd
crowd:stand|Half the building thought that was in
@penalty_end crowd
crowd:boo|The home crowd did not like that power play
@pp crowd
crowd:stand|The crowd counts the passes out loud
@pk crowd
crowd:stand|A standing ovation for a cleared puck
@timeout coach
bench:THREE THINGS|The {t} coach has three things to say and thirty seconds
@timeout crowd
crowd:stand|The organ player gets a turn
@empty crowd
crowd:stand|The crowd yells SHOOT every time somebody touches it
@empty goalie
G_LOOK|{w} watches the empty net from the bench with one leg over the boards
@fight goalie
G_LOOK|{w} leans on his crossbar to watch the fight
@fight linesman
say:LET THEM GO|The linesmen circle and wait for the first clinch
@ot crowd
crowd:hush|Every rush has the building holding its breath
@ot goalie
G_KNEE_UP|{w} gets ready for a lot of breakaways
@final goalie
FIST_PUMP|{w} waits at the crease for the line of teammates
@review any
say:NO WAY|{w} watches the replay with his glove over his mouth
@post goalie
G_SQUARE|{w} kisses the post. It saved him one
@refmiss crowd
crowd:signs|A fan holds a pair of glasses against the glass for the referee
@shot_general goalie
say:STAY WITH IT|{w} talks his defencemen through every shot
@period_end crowd
crowd:wave|The concourse fills up in about ten seconds
@final crowd
crowd:lights|The three stars take a lap with the house lights down
crowd:stand|The ones who stayed to the end get a wave
"""

TARGET = 450
GAP = 15.0                                   # seconds of picture between two of them
CHANCE = {"miss": .55, "post": .9, "save": .30, "freeze": .55, "block": .30, "hit": .45, "faceoff": .22, "offside": .7, "icing": .7, "out": .85, "penalty": .95, "penalty_end": .8,
          "goal": 1.0, "goal_against": .9, "period_start": 1.0, "period_end": 1.0, "fight": 1.0, "fight_end": 1.0, "shift": .35, "away_play": .30, "pp": .4, "pk": .4, "late": .7,
          "empty": .8, "timeout": 1.0, "tv": .9, "review": 1.0, "refmiss": .9, "shot_general": .35, "ot": .5, "final": 1.0}
DELAY = {"goal": 3.4, "goal_against": 6.5, "penalty": 3.0, "freeze": 2.0, "offside": 1.8, "icing": 1.8, "out": 1.8, "fight": 4.0, "fight_end": 2.0, "period_end": 2.0, "period_start": 0.4,
         "miss": 1.2, "save": 1.0, "post": 0.9, "block": 1.0, "hit": 0.9, "tv": 4.5, "review": 0.6, "refmiss": 1.0, "final": 2.5}


def _parse() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    when = who = ""
    cond: List[str] = []
    for ln in BOOK.strip().splitlines():
        if ln.startswith("@"):
            head, who = ln[1:].split(" ", 1)
            when, _, c = head.partition("?")
            cond = [x for x in c.split(",") if x]
            continue
        act, line = ln.split("|", 1)
        rows.append({"id": len(rows) + 1, "when": when, "if": cond, "who": who.strip(), "act": act.split("+"), "line": line})
    return rows


DETAILS = _parse()
BY: Dict[str, List[Dict[str, Any]]] = {}
for _r in DETAILS:
    BY.setdefault(_r["when"], []).append(_r)

UP = ("goal", "goal_against")


class Details:
    """Watches the events of one game and now and then adds something small to them."""

    def __init__(self, seed: int) -> None:
        self.rng = random.Random((int(seed) ^ 0x4D1) & 0x7FFFFFFF)
        self.used: set = set()
        self.last = -99.0
        self.goals: Dict[str, int] = {}

    def triggers(self, ev: Dict[str, Any], loop: Any) -> List[Dict[str, Any]]:
        """What just happened, in the words of the book: when, which side it belongs to, and the men in it."""
        t, m = ev.get("type"), ev.get("meta") or {}
        side = ev.get("side") if ev.get("side") in ("home", "away") else m.get("side") if m.get("side") in ("home", "away") else None
        opp = {"home": "away", "away": "home"}
        out: List[Dict[str, Any]] = []
        add = lambda when, s, w=None, v=None, **k: out.append({"when": when, "side": s, "w": w, "v": v, **k})  # noqa: E731
        late = int(ev.get("period") or 0) == 3 and float(ev.get("t") or 0.0) > 3480.0
        gl = loop.motion.goalie_on
        if t == "attempt" and not m.get("kicked"):
            oc, sh = str(ev.get("outcome") or ""), ev.get("shooter_id")
            if oc == "SAVED" and ev.get("goalie_id"):
                add("save", opp[side], ev["goalie_id"], sh, roles={"goalie": (ev["goalie_id"], sh, opp[side]), "shooter": (sh, ev["goalie_id"], side)})
            elif oc == "MISSED":
                add("post" if m.get("how") == "post" else "miss", side, sh, gl.get(opp[side]), roles={"shooter": (sh, None, side), "goalie": (gl.get(opp[side]), None, opp[side])})
            elif oc == "BLOCKED":
                add("block", opp[side], ev.get("blocker_id"), sh, roles={"blocker": (ev.get("blocker_id"), sh, opp[side]), "shooter": (sh, ev.get("blocker_id"), side)})
            add("shot_general", side, sh, ev.get("goalie_id"))
        elif t == "goal" and side:
            add("goal", side, ev.get("shooter_id"), None, roles={"scorer": (ev.get("shooter_id"), None, side)})
            if not ev.get("empty_net"):
                add("goal_against", opp[side], ev.get("goalie_id"), None, roles={"goalie": (ev.get("goalie_id"), None, opp[side])})
        elif t == "stoppage":
            r = m.get("reason")
            if r in ("freeze", "offside", "icing", "out"):
                add(r, side)
        elif t == "faceoff":
            add("faceoff", m.get("winner_side") or side, m.get("winner_id"), m.get("loser_id"))
            st = str(ev.get("strength") or "")
            if st and st not in ("5v5", "4v4", "3v3", "EV"):
                add("pp", side), add("pk", side)
        elif t == "hit":
            a, b = m.get("hitter_id"), m.get("victim_id")
            s = loop.book.side.get(a)
            if s:
                add("hit", s, a, b, roles={"hitter": (a, b, s), "victim": (b, a, opp[s])})
        elif t == "penalty":
            add("fight_end" if m.get("fight") else "penalty", side, m.get("player_id"), m.get("rival_id") or m.get("victim_id"),
                roles={"victim": (m.get("victim_id"), m.get("player_id"), opp[side])} if side and m.get("victim_id") else {})
        elif t == "fight_beat" and m.get("kind") in ("landed", "brawl"):
            add("fight", side)
        elif t == "penalty_end":
            add("penalty_end", side, m.get("player_id"))
        elif t in ("period_start", "period_end", "final"):
            add(t, self.rng.choice(("home", "away")))
        elif t == "line_change":
            add("shift", side)
            add("away_play", side)
            if int(ev.get("period") or 0) == 4:
                add("ot", side)
        elif t == "ref_error" and m.get("kind") in ("no_call", "missed_trip", "wrong_offside", "soft_penalty"):
            add("refmiss", side or "home", m.get("victim_id") if m.get("kind") in ("no_call", "missed_trip") else m.get("player_id"))
        elif t == "review":
            add("review", side or "home")
        elif t == "coach" and "timeout" in str(ev.get("description") or "").lower():
            add("timeout", side or "home")
        if late and t in ("faceoff", "line_change", "stoppage"):
            add("late", side or "home")
            if ev.get("empty_net") or any(loop.goalie_pulled.get(s) for s in ("home", "away")):
                add("empty", next((s for s in ("home", "away") if loop.goalie_pulled.get(s)), side or "home"))
        if t == "stoppage" and self.rng.random() < 0.14 and not late:
            add("tv", side or "home")
        return out

    def ok(self, row: Dict[str, Any], ev: Dict[str, Any], tr: Dict[str, Any], loop: Any) -> bool:
        s = ev.get("score_after") or {}
        mine, his = int(s.get(tr["side"]) or 0), int(s.get("away" if tr["side"] == "home" else "home") or 0)
        for c in row["if"]:
            if c == "ht" and self.goals.get(str(ev.get("shooter_id"))) != 3:
                return False
            if c in ("home", "away") and tr["side"] != c:
                return False
            if c == "late" and not (int(ev.get("period") or 0) == 3 and float(ev.get("t") or 0.0) > 3480.0 and abs(mine - his) <= 1):
                return False
            if c == "up3" and abs(mine - his) < 3:
                return False
            if c in ("pp", "sh") and str(ev.get("strength_label") or (ev.get("meta") or {}).get("strength_label") or ev.get("strength") or "").upper() not in (("PP", "PPG", "5V4", "5V3", "4V3") if c == "pp" else ("SH", "SHG", "4V5", "3V5")):
                return False
            if c in ("rookie", "vet"):
                a = loop.age_of(ev.get("shooter_id"))
                if a is None or (a > 20 if c == "rookie" else a < 35):
                    return False
        if row["when"] == "late" and not row["if"] and abs(mine - his) > 2:
            return False
        return not ("HATS" in row["line"] and tr["side"] != "home")

    def man(self, row: Dict[str, Any], tr: Dict[str, Any], loop: Any) -> Optional[Any]:
        """(who, the other man, his side), or None when nobody fits."""
        opp = {"home": "away", "away": "home"}
        role, s, mt, pos = row["who"], tr["side"] or "home", loop.motion, loop.book.pos
        got = (tr.get("roles") or {}).get(role)
        if got:
            return got if got[0] else None
        if role in ("crowd", "pa", "crew", "ref", "linesman", "coach", "bench"):
            return (None, None, s)
        if role == "goalie":
            return (mt.goalie_on.get(s), None, s) if mt.goalie_on.get(s) else None
        if role in ("shooter", "scorer", "hitter", "victim", "blocker"):
            return None
        if tr.get("w") and role == "any":
            return (tr["w"], tr.get("v"), s)
        if tr["when"] in ("pp", "pk"):
            n = {x: len(mt.onice.get(x) or []) for x in ("home", "away")}
            if n["home"] == n["away"]:
                return None
            up = "home" if n["home"] > n["away"] else "away"
            s = up if tr["when"] == "pp" else opp[up]
        ids = [p for p in mt.onice.get(s) or [] if p in mt.pos and p != mt.hk.owner and pos(p) != "G" and (role == "any" or (pos(p) in ("D", "LD", "RD")) == (role == "D"))]
        if not ids:
            return None
        w = self.rng.choice(ids)
        foes = [p for p in mt.onice.get(opp[s]) or [] if p in mt.pos]
        v = min(foes, key=lambda q: abs(mt.pos[q][0] - mt.pos[w][0]) + abs(mt.pos[q][1] - mt.pos[w][1]), default=None)
        return (w, v, s)

    def on_event(self, ev: Dict[str, Any], loop: Any) -> Optional[Dict[str, Any]]:
        if ev.get("type") == "goal" and ev.get("shooter_id"):
            k = str(ev["shooter_id"])
            self.goals[k] = self.goals.get(k, 0) + 1
        if ev.get("pt") is None or int(ev.get("period") or 0) >= 5:
            return None
        pt, trs = float(ev["pt"]), self.triggers(ev, loop)
        self.rng.shuffle(trs)
        for tr in trs:
            if (pt - self.last < GAP and tr["when"] not in UP) or self.rng.random() > CHANCE.get(tr["when"], 0.3) or tr["side"] not in ("home", "away"):
                continue
            rows = [r for r in BY.get(tr["when"], []) if r["id"] not in self.used and self.ok(r, ev, tr, loop)]
            special = [r for r in rows if r["if"]]
            rows = special if special and self.rng.random() < (1.0 if any("ht" in r["if"] for r in special) else 0.6) else rows
            self.rng.shuffle(rows)
            for r in rows:
                got = self.man(r, tr, loop)
                if got is None:
                    continue
                w, v, s = got
                nm, on = loop.book.short, {"home": "away", "away": "home"}
                if ("{w}" in r["line"] and not nm(w)) or ("{v}" in r["line"] and not nm(v)):
                    continue
                self.used.add(r["id"])
                at = pt + DELAY.get(tr["when"], 0.8)
                self.last = at
                about = on[s] if r["line"].startswith("The {o}") else s      # the tag names the club the line is about
                return {"id": r["id"], "when": r["when"], "who": r["who"], "act": list(r["act"]), "player_id": w, "victim_id": v, "side": about, "pt": round(at, 2),
                        "line": r["line"].format(w=nm(w) or "", v=nm(v) or "", t=loop.abbr(s) or "", o=loop.abbr(on[s]) or "")}
        return None
