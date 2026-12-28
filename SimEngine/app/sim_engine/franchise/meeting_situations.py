"""Situational GM conversations. Effects take place only on the final answer."""
from typing import NamedTuple


class Answer(NamedTuple):
    label: str
    say: str
    reply: str
    action: str


class Scene(NamedTuple):
    audience: str
    title: str
    gm: str
    player: str
    first: Answer
    second: Answer


SCENES = {
    "situ_last_minute": Scene("skater", "Protect a one-goal lead",
        "We're up one with a minute left. Their goalie heads for the bench. What are you looking for?",
        "I can see the empty net from our blue line. Miss it and we're stuck out there for the draw.",
        Answer("Guard the middle", "Stay inside the dots. Make them go through you.", "Even if I have a step on their point man?", "habit_focus_defense"),
        Answer("Go for the finish", "Get over centre and take the shot yourself.", "If I shoot, we lose a chance to run the clock. You're good with that?", "habit_shoot_more")),
    "situ_two_one": Scene("skater", "Read a two-on-one",
        "On a two-on-one, when do you stop looking across?",
        "I keep waiting for the defender to slide. By then I'm almost behind the net.",
        Answer("Take the early shot", "Shoot before the goalie sets his feet.", "Far pad so my winger has a rebound?", "habit_shoot_more"),
        Answer("Draw the defender", "Sell the shot and slip it through to your partner.", "Can we work on that pass at speed?", "program_skill_passing")),
    "situ_wall": Scene("skater", "Win the wall battle",
        "When their forecheck pins us along the boards, what's your way out?",
        "I can absorb the first hit. It's the second guy who takes the puck.",
        Answer("Initiate contact", "Get your shoulder into the first guy before he sets up.", "That costs legs. You want me trading hits all night?", "habit_play_physical"),
        Answer("Escape on the edges", "Let's work on that tight turn away from pressure.", "Can I get the skating coach to watch my weak side?", "program_skill_skating")),
    "situ_screen": Scene("skater", "Fight for the goalie's sightline",
        "What happens when their biggest defender parks in front of the crease?",
        "I lose the inside lane the second he leans on me.",
        Answer("Build strength", "Let's put some weight-room time into holding your ground.", "How much energy will I have left for the games?", "program_skill_strength"),
        Answer("Move the puck", "Pull him out with a short give-and-go.", "So I should look for the return pass instead of forcing a shot?", "habit_pass_more")),
    "situ_overtime": Scene("skater", "Choose an overtime risk",
        "In open ice, do you want to attack the first gap or wait for the change?",
        "If I pull back, we keep possession. Sometimes that's the only gap we'll get.",
        Answer("Trust the opening", "If you see daylight, take it. I'll live with a miss.", "Even if the other bench gets a rush back?", "bold"),
        Answer("Study the change", "Let's watch how teams sneak a fresh skater behind us.", "Can we start with the camera above the benches?", "program_skill_iq")),
    "situ_whistle": Scene("all", "Handle the extra shove",
        "If someone goes after you once the whistle blows, where's the line?",
        "Easy to say walk away. Everyone on our bench sees who backs down.",
        Answer("Keep your cool", "Point at the scoreboard and skate away. I'll back you.", "You'll say that in front of the room too?", "calm"),
        Answer("Demand discipline", "One swing can cost us the game. I need you in control.", "And if the officials let it go again?", "pressure")),
    "situ_error": Scene("all", "Recover after a costly mistake",
        "What's going through your head after a play you'd like back?",
        "I can still see it on the ride home. Sometimes I'm replaying it at the next faceoff.",
        Answer("Give him a reset", "Take one breath and find the next assignment. You have my trust.", "You're really going to let me move past it?", "reset"),
        Answer("Own the details", "Bring one thing you could change to the next film session.", "Just one? I can probably give you five.", "pressure")),
    "situ_bench": Scene("all", "Challenge a teammate in public",
        "If a teammate misses an assignment twice, who says something?",
        "I want to speak up. I've also seen a bench go quiet for a whole period after that.",
        Answer("Speak privately", "Pull him aside between periods and hear him out.", "What if he thinks I'm trying to take his job?", "calm"),
        Answer("Set the standard", "Call the coverage out right away. Make sure everyone hears it.", "Even if it's a veteran wearing a letter?", "leader")),
    "situ_video": Scene("all", "Take control of the film room",
        "What would you show the room if I handed you the remote?",
        "I'd show the ten seconds before the goal. That's where we stopped talking.",
        Answer("Let him lead", "Run the clip yourself. Start with what you could have done.", "You'll let me pause it before anyone starts pointing fingers?", "leader"),
        Answer("Keep it private", "Show me first. We'll talk it through without an audience.", "Can I be honest about what I saw then?", "reset")),
    "situ_noise": Scene("all", "Deal with boos at home",
        "When the crowd turns on a player, do you hear it down there?",
        "Every word. You start trying to win them back on one play.",
        Answer("Shield him", "You don't owe the crowd a highlight. Play the next shift your way.", "So I can keep it simple even if the noise gets worse?", "calm"),
        Answer("Channel the pressure", "Use that energy. Give them a reason to get on their feet.", "Are you prepared to live with the risks I'll take?", "bold")),
    "situ_routine": Scene("all", "Manage a brutal road trip",
        "What goes first when we get in at three in the morning?",
        "Sleep. Then my legs. I don't want anyone thinking I'm looking for an excuse.",
        Answer("Prioritize recovery", "Skip the optional extras and get some sleep.", "You sure that's not going to count against me?", "rest"),
        Answer("Protect the routine", "Keep the same prep. I need you sharp from puck drop.", "Even if I have to dig deep to get there?", "pressure")),
    "situ_rival": Scene("all", "Face a personal rival",
        "How do you handle a guy who knows exactly how to get under your skin?",
        "I start looking for him every time I'm out there. That's probably what he wants.",
        Answer("Refuse the bait", "Make him chase you. Don't spend the night chasing him.", "So we let the scoreboard settle it?", "calm"),
        Answer("Make it personal", "Use it. I want your best game when he's across from you.", "You want me carrying that edge into the next game too?", "bold")),
    "situ_goalie_rebound": Scene("goalie", "Control second chances",
        "When a low shot comes through traffic, where do you want the rebound?",
        "Corner if I can see it. Lately I'm thinking about my pads before I even see the release.",
        Answer("Book goalie sessions", "Let's isolate the low shots with the goalie coach.", "Can we put a screen in front once I get the feel back?", "program_skill_goalie"),
        Answer("Trust his instincts", "Forget the mechanics for a bit. Just track the puck.", "You're comfortable leaving my technique alone?", "reset")),
    "situ_goalie_hook": Scene("nhl_goalie", "Respond to an early pull",
        "If we pull you early in a rough game, what do you need from me afterward?",
        "Tell me whether I'm getting another start. Sitting there guessing is the worst part.",
        Answer("Commit to a start", "You'll get a start within our next six games.", "That's a start, even if the other guy gets hot?", "goalie_start_opportunity"),
        Answer("Keep the net open", "I won't guarantee the next start. I want you ready either way.", "So I've got to win the crease back in practice?", "pressure")),
    "situ_goalie_puck": Scene("goalie", "Leave the crease on dump-ins",
        "Their forwards are flying in on the dump. Do you come out to play it?",
        "If I hesitate, my defender gets buried. If I rush, there's nobody in the net.",
        Answer("Back his read", "Make the first call and trust your feet.", "You'll stick with me if one takes a bad bounce?", "bold"),
        Answer("Rehearse the exits", "Work through the rim plays with your goalie coach.", "Can we start with the ones on my backhand?", "program_skill_goalie")),
    "situ_point": Scene("defense", "Pinch or hold the blue line",
        "The puck rims up your wall and their winger is already moving. What do you see?",
        "I can beat him to it. I can't always tell if our high forward has me covered.",
        Answer("Protect the rush", "Hold your gap and give up the zone if you have to.", "You're okay losing some offensive pressure?", "habit_focus_defense"),
        Answer("Train the read", "Study the weak side before you commit. Let's get some video work in.", "Can we slow it down and watch the high forward?", "program_skill_iq")),
    "situ_forward": Scene("forward", "Change the first forechecker",
        "You're first in on a retrieval. How do you make that defender hurry?",
        "I can finish the check or cut off his partner. I can't do both.",
        Answer("Finish clean checks", "Make him feel you coming every time.", "Do you want me closing that gap earlier, before he moves the puck?", "habit_play_physical"),
        Answer("Take away the outlet", "Angle him wide and protect the middle.", "So I should give up the hit to stay in the lane?", "habit_focus_defense")),
    "situ_second_unit": Scene("nhl_skater", "Earn the last seconds of a power play",
        "If the first unit leaves you thirty seconds, how do you use them?",
        "Get set fast and get a puck through. First I need a chance to get over the boards.",
        Answer("Promise a power-play look", "You'll get power-play time within five games.", "Will you hold to that if the first unit is scoring?", "power_play_opportunity"),
        Answer("Work on the release", "Give the coaches a reason to pick you. Let's shorten your release.", "You're offering shooting sessions without a spot on the unit?", "program_skill_shooting")),
    "situ_ahl_identity": Scene("ahl_skater", "Build a game that travels to the NHL",
        "If you got the call tomorrow, what part of your game would travel with you?",
        "I get the puck a lot down here. I doubt I'd get those same touches up there.",
        Answer("Build a defensive floor", "Let's work on defending away from the puck.", "You think that's my best route to staying up?", "program_skill_defense"),
        Answer("Develop a creator", "Keep creating chances. Work on making the pass a second sooner.", "Even if it takes longer to get noticed?", "habit_develop_playmaking")),
    "situ_ahl_wait": Scene("ahl", "Watch someone else get called up",
        "When a teammate packs for the NHL and you're still here, what do you tell yourself?",
        "I'm happy for him. Then I go home and wonder what he did that I didn't.",
        Answer("Give him ownership", "Be the player the next newcomer looks to in that room.", "Can I lead here and still push for his spot?", "leader"),
        Answer("Take away the comparison", "I judge you on your own game. You don't have to copy his.", "Then I can stop checking the transaction wire every morning?", "reset")),
}


# Deltas use the same state keys as ordinary player meetings.
REACTIONS = {
    "calm": ("support", {"personal_stress": -4, "focus": 2}, {"trust": 2}),
    "reset": ("support", {"confidence": 4, "morale": 2}, {"trust": 1}),
    "pressure": ("firm", {"focus": 5, "personal_stress": 3}, {"respect": 2, "trust": -2}),
    "leader": ("honest", {"role_satisfaction": 4, "personal_stress": 2}, {"respect": 3}),
    "bold": ("firm", {"confidence": 5, "focus": -2}, {"respect": 1}),
    "rest": ("support", {"personal_stress": -5, "focus": -1}, {"trust": 2}),
}


def eligible(scene, ctx):
    goalie = ctx["is_goalie"]
    pos = ctx["position"]
    return {
        "all": True, "skater": not goalie, "goalie": goalie,
        "forward": pos in ("C", "LW", "RW", "F", "W", "L", "R"),
        "defense": pos in ("D", "LD", "RD"),
        "ahl": ctx["on_ahl"], "ahl_skater": ctx["on_ahl"] and not goalie,
        "nhl_skater": ctx["on_nhl"] and not goalie and not ctx["on_pp"] and not ctx["injured"],
        "nhl_goalie": ctx["on_nhl"] and goalie and not ctx["injured"],
    }[scene.audience]


def answer_choice(answer, player_id):
    from .player_directives import SKILL_CAMPS, TITLES

    action = answer.action
    detail = {
        "reset": "Rebuild confidence and trust.",
        "calm": "Ease stress and help him refocus.",
        "leader": "Give him more responsibility, with added pressure.",
        "pressure": "Push for focus at the risk of losing trust.",
        "bold": "Encourage confidence at the risk of losing focus.",
        "rest": "Ease stress at the cost of some focus.",
    }.get(action)
    approach, state, relationship = REACTIONS.get(action, ("honest", {"focus": 2}, {"communication": 1}))
    outcome = {"profile_changes": {"actor": {"state." + k: v for k, v in state.items()}},
               "relationship": dict(relationship)}
    if action.startswith("habit_"):
        detail = "On-ice instruction · " + TITLES[action]
        outcome.update(gm_directive=action, directive_style="explain")
    elif action.startswith("program_"):
        detail = "Training proposal · " + SKILL_CAMPS[action]["label"]
        outcome.update(gm_program=action, program_style="plan")
    elif action.endswith("_opportunity"):
        approach = "promise"
        outcome["promise"] = {
            "type": action, "player_id": player_id, "description": answer.say,
            "due_games": 6 if action == "goalie_start_opportunity" else 5,
            "success_readiness": 0.5, "failure_readiness": -2.0,
        }
        detail = f"Tracked promise · Due within {outcome['promise']['due_games']} games"
    return {"id": action, "label": answer.label, "detail": detail, "say": answer.say,
            "scenario_reply": answer.reply, "approach": approach, "outcome": outcome}


def build_scene(scene, ctx, iid, name):
    return {
        "interaction_type": iid, "category": "situations", "title": scene.title,
        "dialogue": [{"speaker": "GM", "text": scene.gm}, {"speaker": name, "text": scene.player}],
        "choices": [answer_choice(answer, ctx["player_id"]) for answer in (scene.first, scene.second)],
    }

