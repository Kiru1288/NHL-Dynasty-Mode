"""
NHL Dynasty Mode — Puckr / IceHole template pools.

Expansion v2: 150 tweet templates, 30 meme tweets, 100 Reddit threads.
Full angle taxonomy, tag system, placeholder registry, render + filter utils.
"""

from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Optional, TypedDict


# ---------------------------------------------------------------------------
# TypedDicts
# ---------------------------------------------------------------------------

class TweetTemplate(TypedDict, total=False):
    text: str
    angles: List[str]
    tags: List[str]
    requires: List[str]
    tone: str          # "hot_take" | "analytical" | "narrative" | "chaos" | "cold"


class RedditTemplate(TypedDict, total=False):
    title: str
    body: str
    flair: str
    angles: List[str]
    tags: List[str]
    requires: List[str]
    format: str        # "discussion" | "breakdown" | "postmortem" | "guide" | "rant" | "showoff"


# ---------------------------------------------------------------------------
# Placeholder registry — every key that can appear in a template
# ---------------------------------------------------------------------------

PLACEHOLDER_REGISTRY: Dict[str, str] = {
    # Player
    "name":              "Player full name",
    "first_name":        "Player first name",
    "overall":           "Player current OVR rating (int)",
    "prior_overall":     "Player OVR at start of season (int)",
    "delta_overall":     "OVR change this season (±int)",
    "cap_hit":           "Player cap hit in $M (float)",
    "term":              "Contract term in years (int)",
    "years_remaining":   "Years left on current deal (int)",
    "points":            "Player season points (int)",
    "goals":             "Player season goals (int)",
    "assists":           "Player season assists (int)",
    "ppg":               "Points per game (float, 2dp)",
    "position":          "Player position abbreviation",
    "age":               "Player age (int)",
    "morale":            "Player morale score 0-100 (int)",
    "confidence":        "Player confidence score 0-100 (int)",
    "heat":              "Trade request heat level 0-100 (int)",
    "ntc_type":          "No-trade clause type string",
    "injury_type":       "Injury description string",
    "games_missed":      "Games missed due to injury (int)",
    "games_played":      "Games played (int)",
    "save_pct":          "Goalie save percentage (.3dp)",
    "gaa":               "Goalie goals-against average (float)",
    "shutouts":          "Goalie shutouts (int)",
    # Prospect
    "prospect_name":     "Prospect full name",
    "prospect_overall":  "Prospect projected OVR (int)",
    "prospect_floor":    "Prospect floor OVR (int)",
    "prospect_ceiling":  "Prospect ceiling OVR (int)",
    "prospect_conf":     "Scouting confidence 0-100 (int)",
    "draft_pick":        "Draft pick number (int)",
    "draft_round":       "Draft round (int)",
    "draft_year":        "Draft year (int)",
    "league_of_origin":  "Prospect's current league string",
    # Team
    "team":              "User team name",
    "team_record":       "Team W-L-OT record string",
    "team_rank":         "Team rank in conference (int)",
    "league_rank":       "Team rank league-wide (int)",
    "cap_space":         "Available cap space in $M (float)",
    "salary_cap":        "League salary cap in $M (float)",
    "locker_unity":      "Locker room unity score 0-100 (int)",
    "franchise_rep":     "Org reputation label string",
    "wins":              "Team season wins (int)",
    "losses":            "Team season losses (int)",
    "goal_diff":         "Team goal differential (±int)",
    "pp_pct":            "Power play % (float)",
    "pk_pct":            "Penalty kill % (float)",
    "xgf_pct":          "Expected goals for % (float)",
    # Rival / CPU
    "rival_team":        "CPU rival team name",
    "rival_player":      "Rival team's player name",
    "rival_cap_hit":     "Rival player cap hit in $M (float)",
    "rival_term":        "Rival player contract term (int)",
    "rival_record":      "Rival team W-L-OT record string",
    # Media / Storyline
    "headline":          "Media headline string",
    "reporter":          "Reporter name/handle string",
    "rumor_source":      "Rumor credibility label string",
    "storyline":         "Active storyline label string",
    # Context
    "season":            "Season label e.g. '2027-28'",
    "trade_return":      "Summary of trade return string",
    "trade_asset":       "Asset given up in trade string",
    "offer_sheet_amt":   "Offer sheet AAV in $M (float)",
    "draft_class_rank":  "Draft class quality label string",
    "coach_name":        "Head coach name string",
    "agent_name":        "Player agent name string",
}


# ---------------------------------------------------------------------------
# Angle taxonomy
# ---------------------------------------------------------------------------

ANGLES = [
    "trade_market",       # active trade discussions, deadline, assets
    "contract_battle",    # extensions, FA, arbitration, buyouts
    "locker_room",        # chemistry, conflict, morale, meetings
    "draft_board",        # prospects, scouting, combine, lottery
    "slump_watch",        # player development, underperformance, breakout
    "league_wire",        # standings, rival news, simulation events
    "goaltending",        # goalie performance, tandem decisions
    "injury_watch",       # injuries, recovery, lineup impact
    "rebuild_mode",       # long-term organizational direction
    "win_now",            # contender decisions, deadline buys
    "cap_crisis",         # salary crunch, buyouts, buried contracts
    "media_spin",         # press conferences, reporter bias, narratives
    "ownership_pressure", # mandate changes, fan reaction, payroll
    "dynasty_legacy",     # multi-season history, franchise records
]


# ---------------------------------------------------------------------------
# Tag taxonomy
# ---------------------------------------------------------------------------

TAGS = [
    "trade", "trade_demand", "ntc", "offer_sheet",
    "contract", "extension", "free_agency", "arbitration", "buyout",
    "draft", "prospect", "scouting", "lottery", "development", "callup",
    "rebuild", "tank", "retool", "win_now",
    "cap", "cap_crisis", "buried",
    "goalie", "injury", "lineup",
    "culture", "chemistry", "locker_room", "leadership", "meeting",
    "media", "rumor", "reputation", "agent",
    "rival", "cpu", "owner", "coaching",
    "playoffs", "deadline", "breakout", "slump",
    "analytics", "scouting", "character",
    "life", "retirement", "milestone",
    "meta", "guide", "postmortem", "showoff",
    "meme", "rant", "chaos",
]


# ---------------------------------------------------------------------------
# 150 DYNASTY TWEET TEMPLATES
# ---------------------------------------------------------------------------

DYNASTY_TWEET_TEMPLATES: List[TweetTemplate] = [

    # ── TRADE MARKET ──────────────────────────────────────────────────────

    {
        "text": "just traded {name} for cap space and futures. {cap_space}M opened up. my cap sheet thinks im insane. my timeline thinks it might work. we'll see who's right in 3 years",
        "angles": ["trade_market"], "tags": ["trade", "rebuild"], "requires": ["name", "cap_space"], "tone": "narrative",
    },
    {
        "text": "cpu team just offered me a 1st for {name} at {ppg} PPG. that number should excite me. instead im suddenly unsure if he's worth more than i think",
        "angles": ["trade_market"], "tags": ["trade"], "requires": ["name", "ppg"], "tone": "analytical",
    },
    {
        "text": "made a trade nobody understands. gave up {trade_asset}, got {trade_return}. in 4 years, check back",
        "angles": ["trade_market"], "tags": ["trade"], "requires": ["trade_asset", "trade_return"], "tone": "cold",
    },
    {
        "text": "deadline passed and {team} stood pat. hardest gm call when {team_record} is right on the bubble",
        "angles": ["trade_market"], "tags": ["trade", "deadline"], "requires": ["team", "team_record"], "tone": "cold",
    },
    {
        "text": "rival just gutted their core. division just opened up and im the only one paying attention",
        "angles": ["trade_market", "league_wire"], "tags": ["rival", "win_now"], "requires": ["rival_team"], "tone": "hot_take",
    },
    {
        "text": "{name} has a {ntc_type} and he's not waiving it for a contender. that's a problem. now we negotiate differently",
        "angles": ["trade_market"], "tags": ["trade", "ntc"], "requires": ["name", "ntc_type"], "tone": "analytical",
    },
    {
        "text": "pulled off the deadline buy. {trade_return} in exchange for {cap_space}M and a mid-round pick. win-now mode activated",
        "angles": ["trade_market", "win_now"], "tags": ["trade", "deadline", "win_now"], "requires": ["trade_return", "cap_space"], "tone": "narrative",
    },
    {
        "text": "got lowballed in a trade offer for {name}. they really tried it. the market just told me exactly what not to accept",
        "angles": ["trade_market"], "tags": ["trade"], "requires": ["name"], "tone": "hot_take",
    },
    {
        "text": "three-team trade just went through and none of the gms are satisfied. perfect",
        "angles": ["trade_market"], "tags": ["trade"], "requires": [], "tone": "cold",
    },
    {
        "text": "{name} has a preferred destination list and {team} isn't on it. so now we're doing this the hard way",
        "angles": ["trade_market"], "tags": ["trade", "trade_demand"], "requires": ["name", "team"], "tone": "narrative",
    },
    {
        "text": "retained {cap_hit}M of {name}'s salary to get the deal done. painful now, right later",
        "angles": ["trade_market", "cap_crisis"], "tags": ["trade", "cap"], "requires": ["name", "cap_hit"], "tone": "analytical",
    },
    {
        "text": "just acquired {name} and the locker room reacted immediately. unity at {locker_unity}. the room has opinions",
        "angles": ["trade_market", "locker_room"], "tags": ["trade", "chemistry"], "requires": ["name", "locker_unity"], "tone": "narrative",
    },

    # ── CONTRACT BATTLE ───────────────────────────────────────────────────

    {
        "text": "{name}'s agent called. {cap_hit}M ask. {cap_space}M available. doing the math in real time and it doesn't work. and we're gonna do it anyway probably",
        "angles": ["contract_battle"], "tags": ["contract", "extension"], "requires": ["name", "cap_hit", "cap_space"], "tone": "chaos",
    },
    {
        "text": "extension talks with {name} broke down at {cap_hit}M AAV. he's testing free agency. {rival_team} already circling",
        "angles": ["contract_battle"], "tags": ["extension", "free_agency"], "requires": ["name", "cap_hit", "rival_team"], "tone": "cold",
    },
    {
        "text": "just bought out {name}'s deal. {cap_hit}M dead cap for {term} years. ugly but necessary",
        "angles": ["contract_battle", "cap_crisis"], "tags": ["buyout", "cap"], "requires": ["name", "cap_hit", "term"], "tone": "cold",
    },
    {
        "text": "offer sheet on {rival_player} at {offer_sheet_amt}M. {rival_team} has 7 days. im not bluffing",
        "angles": ["contract_battle"], "tags": ["offer_sheet"], "requires": ["rival_player", "offer_sheet_amt", "rival_team"], "tone": "hot_take",
    },
    {
        "text": "{rival_team} matched our offer sheet. good — now they're attached at {rival_cap_hit}M while im flexible",
        "angles": ["contract_battle"], "tags": ["offer_sheet", "cap"], "requires": ["rival_team", "rival_cap_hit"], "tone": "analytical",
    },
    {
        "text": "signed {name} to {cap_hit}M x {term}. market said he was worth it. ownership said do it. done",
        "angles": ["contract_battle"], "tags": ["contract", "free_agency"], "requires": ["name", "cap_hit", "term"], "tone": "cold",
    },
    {
        "text": "rookie ELC on {name} is a cheat code for {term} more years. use the window while it exists",
        "angles": ["contract_battle", "win_now"], "tags": ["contract", "win_now"], "requires": ["name", "term"], "tone": "analytical",
    },
    {
        "text": "going to arbitration with {name}. relationship might not survive this. {cap_hit}M vs his {cap_hit}M ask. here we go",
        "angles": ["contract_battle"], "tags": ["arbitration", "contract"], "requires": ["name", "cap_hit"], "tone": "narrative",
    },
    {
        "text": "free agency day 1. lost {name} to {rival_team} at {rival_cap_hit}M. knew it was coming. still stings",
        "angles": ["contract_battle"], "tags": ["free_agency"], "requires": ["name", "rival_team", "rival_cap_hit"], "tone": "narrative",
    },
    {
        "text": "the contract i gave {name} looked fine at the time. two years later its buried at {cap_hit}M and he's {overall} OVR. lesson learned",
        "angles": ["contract_battle", "cap_crisis"], "tags": ["contract", "buried", "cap_crisis"], "requires": ["name", "cap_hit", "overall"], "tone": "postmortem",
    },
    {
        "text": "qualifying offer sent to {name}. he accepts or hits RFA market. either way, {team} has leverage",
        "angles": ["contract_battle"], "tags": ["contract", "free_agency"], "requires": ["name", "team"], "tone": "cold",
    },
    {
        "text": "{name} agreed to less term for more AAV. he's betting on himself. I respect it even if it complicates year 3",
        "angles": ["contract_battle"], "tags": ["contract", "extension"], "requires": ["name"], "tone": "analytical",
    },

    # ── LOCKER ROOM ───────────────────────────────────────────────────────

    {
        "text": "locker room unity at {locker_unity}. two guys need a mediator. this is how windows close before they open",
        "angles": ["locker_room"], "tags": ["chemistry", "locker_room"], "requires": ["locker_unity"], "tone": "cold",
    },
    {
        "text": "had a player meeting with {name} and promised more ice time. then roster math happened. morale at {morale}. im incompetent and he knows it",
        "angles": ["locker_room"], "tags": ["meeting", "locker_room"], "requires": ["name", "morale"], "tone": "chaos",
    },
    {
        "text": "{name} just asked for a private meeting. this is either a contract conversation or an NTC conversation. neither is comfortable",
        "angles": ["locker_room", "contract_battle"], "tags": ["meeting", "ntc"], "requires": ["name"], "tone": "narrative",
    },
    {
        "text": "veteran {name} is mentoring our top prospect. the influence on character traits is real. this is how culture builds",
        "angles": ["locker_room", "draft_board"], "tags": ["leadership", "development", "culture"], "requires": ["name", "prospect_name"], "tone": "analytical",
    },
    {
        "text": "promised {name} the captaincy and now three other guys think they earned it too. room feels different this week",
        "angles": ["locker_room"], "tags": ["leadership", "culture"], "requires": ["name"], "tone": "narrative",
    },
    {
        "text": "scratch {name} once and his agent calls. scratch him twice and the media runs with it. this is the job",
        "angles": ["locker_room", "media_spin"], "tags": ["locker_room", "media"], "requires": ["name"], "tone": "cold",
    },
    {
        "text": "locker room is split because we traded {name}. his closest friend is still on the roster and feeling it. unity {locker_unity}",
        "angles": ["locker_room"], "tags": ["chemistry", "trade"], "requires": ["name", "locker_unity"], "tone": "narrative",
    },
    {
        "text": "morale at {morale} after the losing streak. everyone pointing fingers at different things. first good gm instinct is to stay calm",
        "angles": ["locker_room"], "tags": ["locker_room", "slump"], "requires": ["morale"], "tone": "cold",
    },
    {
        "text": "conflict between {name} and a teammate surfaced publicly. didn't catch it early enough. that's on me",
        "angles": ["locker_room"], "tags": ["locker_room", "chemistry"], "requires": ["name"], "tone": "narrative",
    },
    {
        "text": "offered the captaincy to {name}. he thought about it for 48 hours. that pause told me something",
        "angles": ["locker_room"], "tags": ["leadership", "meeting"], "requires": ["name"], "tone": "cold",
    },
    {
        "text": "{name}'s confidence at {confidence}. not a slump — a mental thing. the meeting this week will matter more than the lineup card",
        "angles": ["locker_room", "slump_watch"], "tags": ["meeting", "slump"], "requires": ["name", "confidence"], "tone": "analytical",
    },
    {
        "text": "veteran buying in to a smaller role for the good of the room. that character trait is worth {cap_hit}M in ways that don't show in the box score",
        "angles": ["locker_room"], "tags": ["leadership", "culture"], "requires": ["cap_hit"], "tone": "analytical",
    },

    # ── DRAFT BOARD / PROSPECTS ───────────────────────────────────────────

    {
        "text": "people sleeping on {prospect_name}. {prospect_overall} OVR ceiling, {points} points in {games_played} GP in {league_of_origin}. nobody's watching that league. we are",
        "angles": ["draft_board"], "tags": ["prospect", "scouting"], "requires": ["prospect_name", "prospect_overall"], "tone": "hot_take",
    },
    {
        "text": "just spent 6 hours going through draft board. took {prospect_name} at {draft_pick}. every scouting report contradicts itself. I went with the tape",
        "angles": ["draft_board"], "tags": ["draft", "scouting"], "requires": ["prospect_name", "draft_pick"], "tone": "narrative",
    },
    {
        "text": "late-round dart at {prospect_name} in round {draft_round}. floor is a bust. ceiling is {prospect_ceiling} OVR. that's the bet",
        "angles": ["draft_board"], "tags": ["draft", "prospect"], "requires": ["prospect_name", "draft_round", "prospect_ceiling"], "tone": "analytical",
    },
    {
        "text": "prospect just jumped to {prospect_overall} OVR because of better linemates and real deployment. environment beats upside every time",
        "angles": ["draft_board"], "tags": ["development", "prospect"], "requires": ["prospect_overall"], "tone": "analytical",
    },
    {
        "text": "scouting confidence on {prospect_name} went from {prospect_floor} to {prospect_ceiling} OVR range in one weekend at the combine. now im paying attention",
        "angles": ["draft_board"], "tags": ["prospect", "scouting"], "requires": ["prospect_name", "prospect_floor", "prospect_ceiling"], "tone": "narrative",
    },
    {
        "text": "development camp report on {prospect_name}: everything we hoped. scouting confidence spiked. stash or push him?",
        "angles": ["draft_board"], "tags": ["prospect", "development"], "requires": ["prospect_name"], "tone": "analytical",
    },
    {
        "text": "moved up in the lottery and landed the {draft_pick}th pick. changed the {season} draft strategy entirely. big week",
        "angles": ["draft_board"], "tags": ["lottery", "draft"], "requires": ["draft_pick", "season"], "tone": "narrative",
    },
    {
        "text": "traded back in the draft, stacked picks. someone else just took who i wanted at {draft_pick}. rebuilds require patience i apparently don't have",
        "angles": ["draft_board"], "tags": ["draft", "rebuild"], "requires": ["draft_pick"], "tone": "chaos",
    },
    {
        "text": "lost the lottery at {team_record}. league is rigged. best odds. worst outcome. stacking assets anyway",
        "angles": ["draft_board"], "tags": ["lottery", "tank"], "requires": ["team_record"], "tone": "rant",
    },
    {
        "text": "called up {prospect_name} and immediately his confidence spiked. opportunity does more than a +3 OVR rating ever will",
        "angles": ["draft_board", "slump_watch"], "tags": ["callup", "development"], "requires": ["prospect_name"], "tone": "analytical",
    },
    {
        "text": "buried {prospect_name} in the AHL for 40 games. now the analytics look different. {prospect_overall} OVR on the way up",
        "angles": ["draft_board"], "tags": ["development", "prospect"], "requires": ["prospect_name", "prospect_overall"], "tone": "cold",
    },
    {
        "text": "this draft class is elite. {draft_class_rank} grade across the board. {team} has two first-rounders. this is the year",
        "angles": ["draft_board"], "tags": ["draft", "rebuild"], "requires": ["draft_class_rank", "team"], "tone": "hot_take",
    },

    # ── SLUMP WATCH / DEVELOPMENT ─────────────────────────────────────────

    {
        "text": "{name} went from {prior_overall} to {overall} OVR with nothing but more ice time and better deployment. the sim rewards opportunity",
        "angles": ["slump_watch"], "tags": ["development", "breakout"], "requires": ["name", "prior_overall", "overall"], "tone": "analytical",
    },
    {
        "text": "{name} in a slump. {points} points in {games_played} GP isn't the player we paid {cap_hit}M for. meeting is scheduled",
        "angles": ["slump_watch"], "tags": ["slump", "meeting"], "requires": ["name", "points", "games_played", "cap_hit"], "tone": "cold",
    },
    {
        "text": "analytics say {name} is fine. eye test says something is off. {xgf_pct}% xGF and .{ppg} PPG and im still worried",
        "angles": ["slump_watch"], "tags": ["analytics", "slump"], "requires": ["name", "xgf_pct", "ppg"], "tone": "analytical",
    },
    {
        "text": "{name} just had a career year at {points} points. {overall} OVR and a {ppg} PPG clip. extension is now a different conversation",
        "angles": ["slump_watch", "contract_battle"], "tags": ["breakout", "extension"], "requires": ["name", "points", "overall", "ppg"], "tone": "narrative",
    },
    {
        "text": "challenged {name} in a meeting after the performance dip. he pushed back. i respect it. lineup card doesn't change though",
        "angles": ["slump_watch", "locker_room"], "tags": ["meeting", "slump"], "requires": ["name"], "tone": "cold",
    },
    {
        "text": "{name} breakout started the moment we gave him a real role. {prior_overall} OVR in a bubble wrap, now {overall} OVR with real minutes",
        "angles": ["slump_watch", "draft_board"], "tags": ["breakout", "development"], "requires": ["name", "prior_overall", "overall"], "tone": "narrative",
    },
    {
        "text": "dropped {name} a line change. two games later he's producing. sometimes management is just getting out of the way",
        "angles": ["slump_watch"], "tags": ["slump", "coaching"], "requires": ["name"], "tone": "cold",
    },
    {
        "text": "{name} hasn't scored in {games_missed} games. the narrative is building. we protect him publicly, address it privately",
        "angles": ["slump_watch", "media_spin"], "tags": ["slump", "media"], "requires": ["name", "games_missed"], "tone": "narrative",
    },

    # ── GOALTENDING ───────────────────────────────────────────────────────

    {
        "text": "tandem is cooked. {name} at {save_pct} SV% and .{gaa} GAA through {games_played} GP. pulling the starter isn't an option but it's a conversation",
        "angles": ["goaltending"], "tags": ["goalie", "slump"], "requires": ["name", "save_pct", "gaa", "games_played"], "tone": "cold",
    },
    {
        "text": "goalie controversy starting. backup numbers better than starter. {name} at {save_pct} vs backup at slightly better. this week is important",
        "angles": ["goaltending", "locker_room"], "tags": ["goalie", "lineup"], "requires": ["name", "save_pct"], "tone": "narrative",
    },
    {
        "text": "{name} just posted a {save_pct} SV% in a back-to-back. {shutouts} shutouts this season. he's the reason we're in this race",
        "angles": ["goaltending", "win_now"], "tags": ["goalie", "breakout"], "requires": ["name", "save_pct", "shutouts"], "tone": "narrative",
    },
    {
        "text": "just signed a new goalie at {cap_hit}M. either genius or panic. history will decide. save percentage won't matter if we don't score",
        "angles": ["goaltending", "contract_battle"], "tags": ["goalie", "contract"], "requires": ["cap_hit"], "tone": "chaos",
    },

    # ── LEAGUE WIRE ───────────────────────────────────────────────────────

    {
        "text": "{team} at {team_record} and rank {league_rank}. this isn't the plan but the plan might still work. adjusting",
        "angles": ["league_wire"], "tags": ["rebuild", "rebuild"], "requires": ["team", "team_record", "league_rank"], "tone": "cold",
    },
    {
        "text": "{rival_team} just gave {rival_player} {rival_cap_hit}M x {rival_term}. absolute disaster of a contract. and it helps {team} immensely",
        "angles": ["league_wire"], "tags": ["rival", "contract", "cap"], "requires": ["rival_team", "rival_player", "rival_cap_hit", "rival_term", "team"], "tone": "hot_take",
    },
    {
        "text": "media is reporting {headline}. {reporter} dropped this with zero source. {team_record} record tells a different story",
        "angles": ["league_wire", "media_spin"], "tags": ["media", "rumor"], "requires": ["headline", "reporter", "team_record"], "tone": "rant",
    },
    {
        "text": "standings right now: {team} at {team_record} with {games_played} games left. playoff math is uncomfortable but doable",
        "angles": ["league_wire"], "tags": ["playoffs"], "requires": ["team", "team_record", "games_played"], "tone": "analytical",
    },
    {
        "text": "ownership isn't happy with {team_record}. conversation happened. the message: playoffs or else. timeline just accelerated",
        "angles": ["league_wire", "ownership_pressure"], "tags": ["owner", "rebuild"], "requires": ["team_record", "team"], "tone": "cold",
    },
    {
        "text": "all-star break. {team} at {team_record}. honest assessment: we need to be {wins} wins better in the second half. doable? yes. easy? no",
        "angles": ["league_wire"], "tags": ["playoffs", "rebuild"], "requires": ["team", "team_record", "wins"], "tone": "analytical",
    },
    {
        "text": "power play at {pp_pct}%. penalty kill at {pk_pct}%. special teams are costing {team} 3-5 wins this season. that's the whole story",
        "angles": ["league_wire"], "tags": ["coaching", "analytics"], "requires": ["pp_pct", "pk_pct", "team"], "tone": "analytical",
    },
    {
        "text": "rival just poached our coaching idea and it's working for them. flattering and infuriating simultaneously",
        "angles": ["league_wire"], "tags": ["rival", "coaching"], "requires": ["rival_team"], "tone": "chaos",
    },
    {
        "text": "second-half schedule is brutal. {games_played} games in 45 days with a {team_record} record to protect. find out who this team really is",
        "angles": ["league_wire"], "tags": ["playoffs", "win_now"], "requires": ["games_played", "team_record"], "tone": "narrative",
    },

    # ── INJURY WATCH ──────────────────────────────────────────────────────

    {
        "text": "{name} out with {injury_type}. {games_missed} games minimum. no timeline beyond that. this changes everything about the next 6 weeks",
        "angles": ["injury_watch"], "tags": ["injury", "lineup"], "requires": ["name", "injury_type", "games_missed"], "tone": "cold",
    },
    {
        "text": "injury to {name} during contract year. {cap_hit}M ask was already spicy. now it's complicated for everyone",
        "angles": ["injury_watch", "contract_battle"], "tags": ["injury", "contract"], "requires": ["name", "cap_hit"], "tone": "narrative",
    },
    {
        "text": "{name} cleared for return. we managed minutes through recovery, confidence at {confidence}. cautiously optimistic",
        "angles": ["injury_watch"], "tags": ["injury", "lineup"], "requires": ["name", "confidence"], "tone": "cold",
    },
    {
        "text": "prospect {prospect_name} went down in {league_of_origin}. development clock just paused for {games_missed} games minimum",
        "angles": ["injury_watch", "draft_board"], "tags": ["injury", "prospect"], "requires": ["prospect_name", "league_of_origin", "games_missed"], "tone": "cold",
    },

    # ── REBUILD MODE ──────────────────────────────────────────────────────

    {
        "text": "commit to the rebuild or don't. half-measures at {team_record} is how you end up mediocre for a decade",
        "angles": ["rebuild_mode"], "tags": ["rebuild", "tank"], "requires": ["team_record"], "tone": "hot_take",
    },
    {
        "text": "year {season} of the rebuild. {cap_space}M in space, {draft_pick} first-rounders incoming. the foundation is real",
        "angles": ["rebuild_mode"], "tags": ["rebuild"], "requires": ["season", "cap_space", "draft_pick"], "tone": "narrative",
    },
    {
        "text": "keeping {name} through the rebuild because culture matters. he understands the timeline. {cap_hit}M for that signal is a deal",
        "angles": ["rebuild_mode", "contract_battle"], "tags": ["rebuild", "culture", "contract"], "requires": ["name", "cap_hit"], "tone": "analytical",
    },
    {
        "text": "first full rebuild season complete. {team_record} as expected. the pipeline is real even if the W column isn't",
        "angles": ["rebuild_mode", "draft_board"], "tags": ["rebuild", "tank"], "requires": ["team_record", "team"], "tone": "cold",
    },
    {
        "text": "{team}'s rebuild is ahead of schedule. {team_record} looks better than we projected. ownership is quiet. that's the goal",
        "angles": ["rebuild_mode", "league_wire"], "tags": ["rebuild"], "requires": ["team", "team_record"], "tone": "narrative",
    },

    # ── WIN NOW ───────────────────────────────────────────────────────────

    {
        "text": "the window is open. {name} at {overall} OVR, core on reasonable deals, {cap_space}M to add. if not now, when",
        "angles": ["win_now"], "tags": ["win_now", "deadline"], "requires": ["name", "overall", "cap_space"], "tone": "hot_take",
    },
    {
        "text": "bought at the deadline. {trade_return} in, {trade_asset} and a pick out. this better work because we just leveraged the future",
        "angles": ["win_now", "trade_market"], "tags": ["deadline", "win_now", "trade"], "requires": ["trade_return", "trade_asset"], "tone": "narrative",
    },
    {
        "text": "cup run or cap disaster. no in between at {team_record} with this payroll. we're going for it",
        "angles": ["win_now"], "tags": ["win_now", "playoffs"], "requires": ["team_record"], "tone": "hot_take",
    },
    {
        "text": "veteran signed as a rental at {cap_hit}M for {term} years. no NMC, plays any role. exactly the personality we needed in this room",
        "angles": ["win_now", "contract_battle"], "tags": ["win_now", "free_agency"], "requires": ["cap_hit", "term"], "tone": "cold",
    },

    # ── CAP CRISIS ────────────────────────────────────────────────────────

    {
        "text": "cap situation for {team} in {season}: {cap_space}M in space and {name} still needs a new deal. this is how bad decisions compound",
        "angles": ["cap_crisis"], "tags": ["cap", "cap_crisis"], "requires": ["team", "season", "cap_space", "name"], "tone": "analytical",
    },
    {
        "text": "buried {name} at {cap_hit}M in the minors. dead cap is eating {cap_space}M this season. everything hurts",
        "angles": ["cap_crisis"], "tags": ["buried", "cap_crisis", "cap"], "requires": ["name", "cap_hit", "cap_space"], "tone": "rant",
    },
    {
        "text": "buyout on {name} costs {cap_hit}M over {term} years. keeping him costs {cap_hit}M now. neither is good. that's a cap crisis",
        "angles": ["cap_crisis"], "tags": ["buyout", "cap_crisis"], "requires": ["name", "cap_hit", "term"], "tone": "analytical",
    },

    # ── MEDIA SPIN ────────────────────────────────────────────────────────

    {
        "text": "{reporter} just dropped {headline} with 'sources close to the situation.' my sources say this is speculation dressed as fact",
        "angles": ["media_spin"], "tags": ["media", "rumor"], "requires": ["reporter", "headline"], "tone": "rant",
    },
    {
        "text": "media narrative on {team} right now: {headline}. {team_record} record. one of those is real information",
        "angles": ["media_spin"], "tags": ["media"], "requires": ["team", "headline", "team_record"], "tone": "cold",
    },
    {
        "text": "press conference went sideways because of one honest answer. now {headline} is the story. this is why GMs say nothing",
        "angles": ["media_spin"], "tags": ["media", "reputation"], "requires": ["headline"], "tone": "narrative",
    },
    {
        "text": "anonymous source just dropped a rumor about {name}. credibility: {rumor_source}. acting accordingly",
        "angles": ["media_spin", "trade_market"], "tags": ["rumor", "media"], "requires": ["name", "rumor_source"], "tone": "cold",
    },
    {
        "text": "{reporter}'s timeline on {name} is completely wrong. the paperwork on that move happened 3 weeks ago. media is always last",
        "angles": ["media_spin"], "tags": ["media", "trade"], "requires": ["reporter", "name"], "tone": "hot_take",
    },

    # ── OWNERSHIP PRESSURE ────────────────────────────────────────────────

    {
        "text": "ownership wants a cup in {term} years. my model says {term}+2 years. one of us is right and the other signs my checks",
        "angles": ["ownership_pressure"], "tags": ["owner", "rebuild"], "requires": ["term"], "tone": "chaos",
    },
    {
        "text": "payroll meeting with ownership: {cap_hit}M max spend. the player i want costs {cap_hit}M+. bridging that gap is the actual job",
        "angles": ["ownership_pressure", "contract_battle"], "tags": ["owner", "cap"], "requires": ["cap_hit"], "tone": "narrative",
    },
    {
        "text": "ownership approved the rebuild. that means {term} years of patience before the mandate shifts. clock starts now",
        "angles": ["ownership_pressure", "rebuild_mode"], "tags": ["owner", "rebuild"], "requires": ["term"], "tone": "cold",
    },

    # ── DYNASTY LEGACY ────────────────────────────────────────────────────

    {
        "text": "just looked at the legacy wall. {team} has made {wins} playoff appearances in {term} seasons under this staff. the work shows",
        "angles": ["dynasty_legacy"], "tags": ["milestone", "meta"], "requires": ["team", "wins", "term"], "tone": "narrative",
    },
    {
        "text": "franchise record for {name} tonight. {points} career points in a {team} jersey. this is what building looks like",
        "angles": ["dynasty_legacy"], "tags": ["milestone"], "requires": ["name", "points", "team"], "tone": "narrative",
    },
    {
        "text": "retired {name}'s number. drafted him, developed him, won with him. the full arc. this is the real franchise mode payoff",
        "angles": ["dynasty_legacy"], "tags": ["retirement", "milestone"], "requires": ["name"], "tone": "narrative",
    },
    {
        "text": "season {season} recap: {team} went {team_record}. not the result we wanted. history remembers the decision-making, not just the wins",
        "angles": ["dynasty_legacy"], "tags": ["meta", "postmortem"], "requires": ["season", "team", "team_record"], "tone": "cold",
    },
    {
        "text": "gm career stat: {wins} wins, {losses} losses, {wins} playoff appearances, {wins} cup runs. the record is what it is",
        "angles": ["dynasty_legacy"], "tags": ["meta"], "requires": ["wins", "losses"], "tone": "cold",
    },

    # ── ADDITIONAL HOT TAKES / NARRATIVE ──────────────────────────────────

    {
        "text": "three scouts, three completely different reads on {prospect_name}. I'm the tiebreaker. love this job",
        "angles": ["draft_board"], "tags": ["scouting", "draft"], "requires": ["prospect_name"], "tone": "narrative",
    },
    {
        "text": "just realized my entire franchise philosophy emerged from decisions i made under pressure. turns out i'm an analytics-first org. didn't choose it",
        "angles": ["dynasty_legacy", "rebuild_mode"], "tags": ["meta", "culture"], "requires": [], "tone": "narrative",
    },
    {
        "text": "{name} and {rival_player} got into it publicly. both are on my radar now for different reasons",
        "angles": ["locker_room", "trade_market"], "tags": ["chemistry", "rival"], "requires": ["name", "rival_player"], "tone": "cold",
    },
    {
        "text": "just hit the {salary_cap}M cap ceiling for the first time. this is what winning looks like. it's uncomfortable",
        "angles": ["cap_crisis", "win_now"], "tags": ["cap", "win_now"], "requires": ["salary_cap"], "tone": "narrative",
    },
    {
        "text": "{name}'s life event changed his priorities heading into free agency. money still talks but location now matters more. adjusted the pitch",
        "angles": ["contract_battle", "locker_room"], "tags": ["life", "free_agency"], "requires": ["name"], "tone": "analytical",
    },
    {
        "text": "agent for {name} wants a no-movement clause. I want term. we're negotiating two different contracts right now",
        "angles": ["contract_battle"], "tags": ["contract", "ntc", "agent"], "requires": ["name", "agent_name"], "tone": "cold",
    },
    {
        "text": "{coach_name}'s system has transformed {name}'s defensive numbers. {overall} OVR is underselling what he brings. extension makes sense",
        "angles": ["slump_watch", "contract_battle"], "tags": ["coaching", "extension", "analytics"], "requires": ["coach_name", "name", "overall"], "tone": "analytical",
    },
    {
        "text": "organization reputation is '{franchise_rep}'. that took {term} years to build. agents know it. prospects know it. it moves free agency",
        "angles": ["dynasty_legacy"], "tags": ["reputation", "culture"], "requires": ["franchise_rep", "term"], "tone": "cold",
    },
]


# ---------------------------------------------------------------------------
# 30 MEME / SHITPOST TWEET TEMPLATES
# ---------------------------------------------------------------------------

MEME_TWEET_TEMPLATES: List[TweetTemplate] = [
    {
        "text": "me: *has 1 good deadline*\nmedia: genius gm, untouchable\nme: *one bad move*\nmedia: {team} is cooked, fire everyone",
        "tags": ["meme"], "requires": ["team"], "tone": "chaos",
    },
    {
        "text": "scouting report: 'limited NHL upside'\nalso {name}: {overall} OVR in year 3\nme: …did we read the same document",
        "tags": ["meme"], "requires": ["name", "overall"], "tone": "chaos",
    },
    {
        "text": "cpu gm just gave a {age}yo {cap_hit}M to play depth minutes\nim not saying the ai is bad at contracts but\n*takes notes aggressively*",
        "tags": ["meme", "cpu"], "requires": ["age", "cap_hit"], "tone": "chaos",
    },
    {
        "text": "agent: {name} wants {cap_hit}M\nme: thats insane\nalso me: *checks {cap_space}M cap space*\nalso also me: he's right though",
        "tags": ["meme", "contract"], "requires": ["name", "cap_hit", "cap_space"], "tone": "chaos",
    },
    {
        "text": "my plan was rebuild\nmarket said contend\nownership said stanley cup\n{season}: {team} at {team_record} and im cooked",
        "tags": ["meme", "rebuild"], "requires": ["season", "team", "team_record"], "tone": "chaos",
    },
    {
        "text": "promised {name} more ice time in a meeting\nhockey gods: *immediately injure three guys*\nme: the simulation is conscious and hates me",
        "tags": ["meme", "injury"], "requires": ["name"], "tone": "chaos",
    },
    {
        "text": "'trust the process' i whisper as {team} sits {team_record}\n{term} years later: actually worked perfectly\nprocess vindicated",
        "tags": ["meme", "rebuild"], "requires": ["team", "team_record", "term"], "tone": "chaos",
    },
    {
        "text": "{rival_team} gave up their franchise piece for futures\neveryone: that's cooked\nme: 👀 checking back in 4 years",
        "tags": ["meme", "rival"], "requires": ["rival_team"], "tone": "chaos",
    },
    {
        "text": "draft board:\nround 1: 'elite potential, franchise upside'\nround 5: 'limited ceiling, project'\nalso round 5 guy: {prospect_overall} OVR in the show 👁️👄👁️",
        "tags": ["meme", "draft"], "requires": ["prospect_overall"], "tone": "chaos",
    },
    {
        "text": "entire franchise built on hope that {name} hits {overall} OVR ceiling\nif he doesn't im literally done\nits fine\nits fine\neverything is fine",
        "tags": ["meme", "development"], "requires": ["name", "overall"], "tone": "chaos",
    },
    {
        "text": "gm brain at 2am:\n- should i trade {name}?\n- what's his actual ceiling?\n- is {cap_hit}M too much?\n- what if he's actually underrated?\n[no sleep]",
        "tags": ["meme", "trade"], "requires": ["name", "cap_hit"], "tone": "chaos",
    },
    {
        "text": "agent says {name} wants 'winning culture'\nalso the market: {rival_cap_hit}M AAV from a 15th-place team\nalright fair",
        "tags": ["meme", "agent", "contract"], "requires": ["name", "rival_cap_hit"], "tone": "chaos",
    },
    {
        "text": "me before deadline: disciplined, patient, building the right way\nme 10 minutes before deadline: yeah okay fine let's trade for {name}",
        "tags": ["meme", "deadline", "trade"], "requires": ["name"], "tone": "chaos",
    },
    {
        "text": "scouting department: 'we love {prospect_name} at this value'\nalso scouting department, week later: 'we're less confident now'\nme: ???",
        "tags": ["meme", "scouting"], "requires": ["prospect_name"], "tone": "chaos",
    },
    {
        "text": "cpu gm: *builds perfect roster on a {cap_space}M budget*\nalso cpu gm: *gives {rival_player} {rival_cap_hit}M in the same week*\nhow",
        "tags": ["meme", "cpu", "cap"], "requires": ["cap_space", "rival_player", "rival_cap_hit"], "tone": "chaos",
    },
    {
        "text": "locker room unity: 94\nmorale: 91\nalso the media: '{team} is fractured, sources say'\nsources are lying",
        "tags": ["meme", "media", "locker_room"], "requires": ["team"], "tone": "chaos",
    },
    {
        "text": "analyst: {name} is clearly in decline\nme: he's {age}. he's fine\nalso {name}: immediately drops {delta_overall} OVR\n\n...okay",
        "tags": ["meme", "analytics", "slump"], "requires": ["name", "age", "delta_overall"], "tone": "chaos",
    },
    {
        "text": "ownership: 'make the playoffs or else'\nme: it's game 14\nowner: 'yes'\n\n[franchise anxiety intensifies]",
        "tags": ["meme", "owner"], "requires": [], "tone": "chaos",
    },
    {
        "text": "prospect ranked {draft_pick}th overall\nmy scouts: 'elite, can't miss'\ntheir scouts: 'project, developmental'\nme: *takes him, shakes*",
        "tags": ["meme", "draft", "scouting"], "requires": ["draft_pick"], "tone": "chaos",
    },
    {
        "text": "'{name} demands a trade'\nbro has {morale} morale and hasn't been scratched once\nthe character trait simulation is working as intended",
        "tags": ["meme", "trade_demand", "character"], "requires": ["name", "morale"], "tone": "chaos",
    },
    {
        "text": "my cap projection for year 5:\nme: it'll work out\nalso me: *stares at {cap_space}M of space disappearing in real time*\nit won't work out",
        "tags": ["meme", "cap", "cap_crisis"], "requires": ["cap_space"], "tone": "chaos",
    },
    {
        "text": "three-team trade on the table\nteam A: wants picks\nteam B: wants a player\nme: wants both and giving neither\ndeadline in 4 hours",
        "tags": ["meme", "trade", "deadline"], "requires": [], "tone": "chaos",
    },
    {
        "text": "coach {coach_name}: 'i need depth scoring'\nme: i have {cap_space}M\ncoach: 'so no depth scoring'\nme: correct",
        "tags": ["meme", "cap", "coaching"], "requires": ["coach_name", "cap_space"], "tone": "chaos",
    },
    {
        "text": "the era where i gave {name} a {cap_hit}M extension and immediately watched him decline is called the {season} era\nwe don't talk about {season}",
        "tags": ["meme", "contract", "slump"], "requires": ["name", "cap_hit", "season"], "tone": "chaos",
    },
    {
        "text": "rebuild status update:\nyear 1: terrible\nyear 2: still terrible\nyear 3: aggressively terrible\nyear 4: wait, {team_record}? oh. oh no we're good",
        "tags": ["meme", "rebuild"], "requires": ["team_record"], "tone": "chaos",
    },
    {
        "text": "cpu team simulating trades at 3am while im asleep\nwoke up to: {rival_team} acquires {name}\nIM WHAT",
        "tags": ["meme", "cpu", "trade"], "requires": ["rival_team", "name"], "tone": "chaos",
    },
    {
        "text": "journalism:\n{reporter}: 'sources say {team} close to {headline}'\nalso {reporter}: wrong\nalso also {reporter}: 'new sources say—'\n\nblocked",
        "tags": ["meme", "media"], "requires": ["reporter", "team", "headline"], "tone": "chaos",
    },
    {
        "text": "asked {name} to waive his {ntc_type}\nhim: 'i'll think about it'\nhim, 3 weeks later: 'no'\nme: [entire trade collapses]",
        "tags": ["meme", "ntc", "trade"], "requires": ["name", "ntc_type"], "tone": "chaos",
    },
    {
        "text": "honestly the {season} draft class saved this franchise\nme, who drafted {prospect_name} in round {draft_round} and expected nothing: smart",
        "tags": ["meme", "draft", "prospect"], "requires": ["season", "prospect_name", "draft_round"], "tone": "chaos",
    },
    {
        "text": "my gm philosophy:\nyear 1-3: patience, culture, development\nyear 4: *one bad week*\nyear 4 still: okay fine let's win now",
        "tags": ["meme", "rebuild", "win_now"], "requires": [], "tone": "chaos",
    },
]


# ---------------------------------------------------------------------------
# 100 REDDIT THREAD TEMPLATES
# ---------------------------------------------------------------------------

REDDIT_THREAD_TEMPLATES: List[RedditTemplate] = [

    # ── SCOUTING / DRAFT ──────────────────────────────────────────────────

    {
        "title": "Why your read on {prospect_name} is probably wrong — and how to fix it",
        "body": "Scouting confidence on {prospect_name} was sitting in the {prospect_floor}-{prospect_ceiling} OVR range with total disagreement between my staff. Through {games_played} GP in {league_of_origin} he posted {points} points. At what point does production override projection?",
        "flair": "Scouting", "angles": ["draft_board"], "tags": ["scouting", "prospect"],
        "requires": ["prospect_name", "prospect_floor", "prospect_ceiling"], "format": "discussion",
    },
    {
        "title": "Draft day breakdown: round-by-round decisions at pick {draft_pick}",
        "body": "Full walkthrough of my {season} draft logic. Why I moved up, who I passed on at {draft_pick}, and which late-round swings at round {draft_round} already have me nervous/excited.",
        "flair": "Draft", "angles": ["draft_board"], "tags": ["draft"],
        "requires": ["draft_pick", "season"], "format": "breakdown",
    },
    {
        "title": "{draft_class_rank} draft class eval: what I got right, what I missed",
        "body": "Season-end audit of every pick. Scouting grade at draft vs current OVR. Which prospects exceeded their ceiling, which ones capped out early. What I'd change.",
        "flair": "Draft", "angles": ["draft_board"], "tags": ["draft", "postmortem"],
        "requires": ["draft_class_rank"], "format": "postmortem",
    },
    {
        "title": "Lottery loss at {team_record} — the probabilistic acceptance guide",
        "body": "Best odds. Worst outcome. {team} had {draft_pick}% lottery odds and got nothing. How do you rebuild your draft capital after this? Asset accumulation thread.",
        "flair": "Rebuild", "angles": ["draft_board"], "tags": ["lottery", "tank", "rebuild"],
        "requires": ["team_record", "draft_pick", "team"], "format": "guide",
    },
    {
        "title": "{prospect_name} tape breakdown: what the OVR isn't telling you",
        "body": "Projected at {prospect_overall} OVR with {prospect_conf}% scouting confidence. The tape suggests something different. Breaking down the evaluation gap and when to trust the model vs what you see.",
        "flair": "Scouting", "angles": ["draft_board"], "tags": ["scouting", "prospect"],
        "requires": ["prospect_name", "prospect_overall", "prospect_conf"], "format": "breakdown",
    },
    {
        "title": "Hidden gems: late-round prospects that outperformed projections",
        "body": "Started with a {draft_round}rd round pick and {prospect_floor} OVR floor. {prospect_name} is now at {prospect_overall} OVR. What did we see that others didn't, and how do you find the next one?",
        "flair": "Scouting", "angles": ["draft_board"], "tags": ["prospect", "scouting"],
        "requires": ["draft_round", "prospect_name", "prospect_overall"], "format": "breakdown",
    },
    {
        "title": "Development acceleration: what actually moves the OVR needle",
        "body": "{name} went from {prior_overall} to {overall} OVR in one season. Nothing changed in his potential — everything changed in his deployment, linemates, and minutes. Full environment breakdown.",
        "flair": "Development", "angles": ["draft_board", "slump_watch"], "tags": ["development", "breakout"],
        "requires": ["name", "prior_overall", "overall"], "format": "breakdown",
    },
    {
        "title": "Stash vs push: when to keep prospects in the minors",
        "body": "{prospect_name} at {prospect_overall} OVR is ready by every metric. But the NHL roster at {team_record} doesn't have room. How long do you stash before it damages development?",
        "flair": "Development", "angles": ["draft_board"], "tags": ["prospect", "development"],
        "requires": ["prospect_name", "prospect_overall", "team_record"], "format": "discussion",
    },
    {
        "title": "Scouting staff accuracy audit — mine is broken and here's the evidence",
        "body": "Tracked every projection vs reality over {term} seasons. My scouts were right {wins}% of the time in round 1. Round 4+? Coin flip. Should we trust late reports at all?",
        "flair": "Scouting", "angles": ["draft_board"], "tags": ["scouting", "meta"],
        "requires": ["term", "wins"], "format": "breakdown",
    },
    {
        "title": "Is {prospect_name} actually worth two firsts? The case for and against",
        "body": "Ceiling {prospect_ceiling} OVR, {prospect_conf}% confidence. Position scarcity premium is real. But trading two firsts for a projection is terrifying. Make the case either way.",
        "flair": "Trade", "angles": ["draft_board", "trade_market"], "tags": ["prospect", "trade"],
        "requires": ["prospect_name", "prospect_ceiling", "prospect_conf"], "format": "discussion",
    },

    # ── CONTRACT / CAP ────────────────────────────────────────────────────

    {
        "title": "The {name} extension I almost signed — and why walking away was right",
        "body": "He wanted {cap_hit}M x {term}. I offered {cap_hit}M x 3. Personality, morale ({morale}), and locker room dynamics made me think twice. The cap math that saved the franchise.",
        "flair": "Contracts", "angles": ["contract_battle"], "tags": ["contract", "extension"],
        "requires": ["name", "cap_hit", "term", "morale"], "format": "postmortem",
    },
    {
        "title": "Year-5 cap explosion survival guide for {team}",
        "body": "Starting {season} with {cap_space}M space and {wins} guys needing new deals. Front-load vs back-load, retained salary math, internal raises — full cap planning thread.",
        "flair": "Contracts", "angles": ["contract_battle", "cap_crisis"], "tags": ["cap", "extension"],
        "requires": ["team", "season", "cap_space", "wins"], "format": "guide",
    },
    {
        "title": "Offer sheet strategy: when to pull the trigger on {rival_player}",
        "body": "RFA at {prospect_overall} OVR on {rival_team}'s books. Our {offer_sheet_amt}M offer sheet would force their hand. The risk/reward of burning a rival relationship for one player.",
        "flair": "Contracts", "angles": ["contract_battle"], "tags": ["offer_sheet"],
        "requires": ["rival_player", "rival_team", "offer_sheet_amt"], "format": "discussion",
    },
    {
        "title": "Arbitration with {name}: the aftermath no one talks about",
        "body": "We won at {cap_hit}M. He wanted more. The relationship damage after an arbitration ruling — how long it takes to recover, what it costs in morale, future negotiations.",
        "flair": "Contracts", "angles": ["contract_battle"], "tags": ["arbitration", "contract"],
        "requires": ["name", "cap_hit"], "format": "postmortem",
    },
    {
        "title": "Buried contract on {name} at {cap_hit}M: escape routes ranked",
        "body": "{name} is {overall} OVR and {cap_hit}M against the cap with {years_remaining} years remaining. Buyout math, trade potential, waiver risk — what's actually available to you?",
        "flair": "Contracts", "angles": ["cap_crisis"], "tags": ["buried", "buyout", "cap_crisis"],
        "requires": ["name", "cap_hit", "overall", "years_remaining"], "format": "guide",
    },
    {
        "title": "ELC exploitation: maximizing your window with {name} on entry-level",
        "body": "{name} at {overall} OVR for {cap_hit}M is the most important player on the cap sheet. How do you build around cheap production before the raise hits in {season}?",
        "flair": "Contracts", "angles": ["contract_battle", "win_now"], "tags": ["contract", "win_now"],
        "requires": ["name", "overall", "cap_hit", "season"], "format": "guide",
    },
    {
        "title": "Free agency day 1 losers — and why it's okay",
        "body": "Lost {name} to {rival_team} at {rival_cap_hit}M. {cap_space}M still available. Sometimes the best move is letting the market overpay and pivoting to the next target.",
        "flair": "Contracts", "angles": ["contract_battle"], "tags": ["free_agency"],
        "requires": ["name", "rival_team", "rival_cap_hit", "cap_space"], "format": "postmortem",
    },
    {
        "title": "Agent relationships: the long-term cost of a bad negotiation",
        "body": "Lowballed {name} at {cap_hit}M when market was clearly higher. Agent {agent_name} has {wins} clients in the league. The compound cost of one bad deal across future negotiations.",
        "flair": "Contracts", "angles": ["contract_battle"], "tags": ["agent", "reputation"],
        "requires": ["name", "cap_hit", "agent_name", "wins"], "format": "breakdown",
    },
    {
        "title": "Cap structure by franchise phase: what to prioritize and when",
        "body": "Tank phase vs build phase vs contend phase contract strategy. How {team}'s {cap_space}M space changes meaning at {team_record}. Thread for long-term cap thinking.",
        "flair": "Contracts", "angles": ["contract_battle", "rebuild_mode"], "tags": ["cap", "meta"],
        "requires": ["team", "cap_space", "team_record"], "format": "guide",
    },
    {
        "title": "No-trade and no-movement clauses: the negotiation most GMs lose",
        "body": "{name} wanted a {ntc_type}. I gave a limited NMC instead. The difference matters when you're trying to move him at the deadline {years_remaining} years later.",
        "flair": "Contracts", "angles": ["contract_battle", "trade_market"], "tags": ["ntc", "contract"],
        "requires": ["name", "ntc_type", "years_remaining"], "format": "guide",
    },

    # ── TRADE / DEADLINE ──────────────────────────────────────────────────

    {
        "title": "Trade deadline strategy: the full decision tree at {team_record}",
        "body": "Sell vs hold vs buy framework at {league_rank} in conference with {cap_space}M in space. Rental value calculations, draft capital math, competitive window math.",
        "flair": "Trade", "angles": ["trade_market"], "tags": ["deadline", "trade"],
        "requires": ["team_record", "league_rank", "cap_space"], "format": "guide",
    },
    {
        "title": "{name} trade postmortem: what went wrong",
        "body": "Moved {name} at {ppg} PPG and {overall} OVR for {trade_return}. Locker room unity dropped to {locker_unity}. Six months later — did I read the return correctly?",
        "flair": "Trade", "angles": ["trade_market", "locker_room"], "tags": ["trade", "postmortem"],
        "requires": ["name", "ppg", "overall", "trade_return", "locker_unity"], "format": "postmortem",
    },
    {
        "title": "Three trade scenarios for {name} — which one do you take?",
        "body": "Option A: prospect + picks. Option B: NHL player + cap relief. Option C: wait and trade deadline premium. Modeling the probability-weighted outcome of each.",
        "flair": "Trade", "angles": ["trade_market"], "tags": ["trade"],
        "requires": ["name"], "format": "discussion",
    },
    {
        "title": "The trade that looked terrible and aged incredibly well",
        "body": "Everyone called it a panic move when I gave up {trade_asset} for {trade_return}. {season} later — full accounting of why the analytics said yes when the optics said no.",
        "flair": "Trade", "angles": ["trade_market"], "tags": ["trade"],
        "requires": ["trade_asset", "trade_return", "season"], "format": "breakdown",
    },
    {
        "title": "CPU trading behavior: patterns, tells, and how to exploit them",
        "body": "{rival_team} trades the same profile of player every deadline. {rival_player} getting moved at {rival_cap_hit}M proves the pattern. What CPU GMs consistently miss.",
        "flair": "Meta", "angles": ["trade_market"], "tags": ["cpu", "trade"],
        "requires": ["rival_team", "rival_player", "rival_cap_hit"], "format": "breakdown",
    },
    {
        "title": "When a player's NTC makes your trade impossible — solutions thread",
        "body": "{name} has a {ntc_type} and won't waive for the destination we need. Meeting went nowhere at morale {morale}. What are the real options when the player holds all the cards?",
        "flair": "Trade", "angles": ["trade_market", "locker_room"], "tags": ["ntc", "trade"],
        "requires": ["name", "ntc_type", "morale"], "format": "discussion",
    },
    {
        "title": "Retained salary trades: when to pay the premium and when to walk",
        "body": "Retained {cap_hit}M to move {name}. Dead cap math over {years_remaining} years vs the prospect haul we got. Was the premium worth the asset return?",
        "flair": "Trade", "angles": ["trade_market", "cap_crisis"], "tags": ["trade", "cap"],
        "requires": ["cap_hit", "name", "years_remaining"], "format": "breakdown",
    },
    {
        "title": "How I almost ruined my franchise at the trade deadline — cautionary tale",
        "body": "Was {term} hours from trading {trade_asset} for a rental at {cap_hit}M. What stopped me, what the analytics said, and why deadline panic is a real psychological trap.",
        "flair": "Trade", "angles": ["trade_market"], "tags": ["deadline", "trade", "postmortem"],
        "requires": ["term", "trade_asset", "cap_hit"], "format": "postmortem",
    },

    # ── LOCKER ROOM / CULTURE ─────────────────────────────────────────────

    {
        "title": "Locker room conflict cost me a Stanley Cup window — full timeline",
        "body": "Unity was {locker_unity} going into the stretch run. A move involving {name} broke two relationships I didn't know were load-bearing. How one trade can undo three years of culture.",
        "flair": "Culture", "angles": ["locker_room"], "tags": ["chemistry", "culture"],
        "requires": ["locker_unity", "name"], "format": "postmortem",
    },
    {
        "title": "Player meetings guide: what conversations actually change outcomes",
        "body": "Tested every meeting type across multiple seasons. Promised {name} more ice time (morale {morale}). Which commitments move the needle, which ones backfire, and what you can't unsay.",
        "flair": "Culture", "angles": ["locker_room"], "tags": ["meeting", "culture"],
        "requires": ["name", "morale"], "format": "guide",
    },
    {
        "title": "The captaincy conversation that went sideways",
        "body": "Offered {name} the C. He asked for 48 hours. Room found out before he answered. Three different players now have opinions. How to recover when the selection process becomes a storyline.",
        "flair": "Culture", "angles": ["locker_room"], "tags": ["leadership", "culture"],
        "requires": ["name"], "format": "postmortem",
    },
    {
        "title": "How I accidentally built elite chemistry at {team}",
        "body": "Unity at {locker_unity}, morale {morale}. I didn't plan this — it emerged from specific player acquisitions and coaching philosophy over {term} seasons. Breaking down what actually compounds.",
        "flair": "Culture", "angles": ["locker_room"], "tags": ["culture", "chemistry"],
        "requires": ["team", "locker_unity", "morale", "term"], "format": "breakdown",
    },
    {
        "title": "Mentor-prospect pairing: which veteran traits actually transfer",
        "body": "Put {name} ({overall} OVR) in a mentor role for {prospect_name}. Character interaction logged measurable changes over {games_played} games. Thread on what transfers and what doesn't.",
        "flair": "Development", "angles": ["locker_room", "draft_board"], "tags": ["leadership", "development"],
        "requires": ["name", "overall", "prospect_name", "games_played"], "format": "breakdown",
    },
    {
        "title": "Character system deep dive: why two {overall} OVR players react completely differently",
        "body": "Same rating, opposite reactions to scratches, lineup changes, trade rumors. {name} vs another {overall} OVR forward — the hidden attributes that make the simulation believable.",
        "flair": "Culture", "angles": ["locker_room"], "tags": ["character"],
        "requires": ["overall", "name"], "format": "breakdown",
    },
    {
        "title": "The trade demand I should have seen coming — dissatisfaction system explained",
        "body": "{name}'s heat reached {heat} before I even noticed. Escalation stages, subtle signals, what the meeting history was telling me. Full postmortem on a preventable crisis.",
        "flair": "Culture", "angles": ["locker_room", "trade_market"], "tags": ["trade_demand", "character"],
        "requires": ["name", "heat"], "format": "postmortem",
    },
    {
        "title": "Off-ice events that changed my franchise — and how to manage them",
        "body": "Three life events this season affected player priorities in negotiations. {name}'s situation shifted the {cap_hit}M conversation entirely. The simulation respects personhood and it matters.",
        "flair": "Culture", "angles": ["locker_room", "contract_battle"], "tags": ["life", "culture"],
        "requires": ["name", "cap_hit"], "format": "breakdown",
    },
    {
        "title": "Relationship map of {team}'s org — vulnerability analysis",
        "body": "Mapped every significant player relationship. Two pairs are load-bearing for team unity. One departure could collapse it. What does your org's dependency graph look like?",
        "flair": "Culture", "angles": ["locker_room"], "tags": ["culture", "chemistry"],
        "requires": ["team"], "format": "discussion",
    },
    {
        "title": "Promise tracking: what broke my franchise reputation with players",
        "body": "Made {wins} promises across {term} seasons. Kept {losses}% of them. The specific broken commitments that damaged trust — and how reputation follows you across negotiations for years.",
        "flair": "Culture", "angles": ["locker_room", "dynasty_legacy"], "tags": ["reputation", "meeting"],
        "requires": ["wins", "term", "losses"], "format": "postmortem",
    },
    {
        "title": "Coaching decisions that split the locker room — what I'd change",
        "body": "Playing time allocation controversy involving {name} dropped unity to {locker_unity}. Which coaching calls create chemistry damage, and when is performance worth the locker room cost?",
        "flair": "Culture", "angles": ["locker_room"], "tags": ["coaching", "chemistry"],
        "requires": ["name", "locker_unity"], "format": "postmortem",
    },

    # ── REBUILD / TANKING ─────────────────────────────────────────────────

    {
        "title": "8-season rebuild timeline for {team} — the full arc",
        "body": "Year-by-year breakdown from {team_record} at the bottom to {wins} playoff appearances. What the early pain was for, when the prospects arrived, which draft classes carried the load.",
        "flair": "Rebuild", "angles": ["rebuild_mode", "draft_board"], "tags": ["rebuild", "meta"],
        "requires": ["team", "team_record", "wins"], "format": "breakdown",
    },
    {
        "title": "Tank or retool? The decision framework nobody explains clearly",
        "body": "At {team_record} with {cap_space}M and {league_rank} in the league — is the talent gap actually too large to bridge, or are we one piece away? Expected value math for both paths.",
        "flair": "Rebuild", "angles": ["rebuild_mode"], "tags": ["tank", "rebuild"],
        "requires": ["team_record", "cap_space", "league_rank"], "format": "guide",
    },
    {
        "title": "The rebuild I blew by contending too early — postmortem",
        "body": "Had the assets and the patience. Then ownership pressure at {team_record} pushed a premature win-now pivot. Three years of cap inefficiency later, explaining how it collapsed.",
        "flair": "Rebuild", "angles": ["rebuild_mode", "ownership_pressure"], "tags": ["rebuild", "owner"],
        "requires": ["team_record"], "format": "postmortem",
    },
    {
        "title": "Keeping a star through the rebuild: {name} case study",
        "body": "{name} at {overall} OVR agreed to stay through {term} years of rebuild. The messaging, the promises, the morale management at {morale}. How to keep your anchor without lying to him.",
        "flair": "Rebuild", "angles": ["rebuild_mode", "locker_room"], "tags": ["rebuild", "culture"],
        "requires": ["name", "overall", "term", "morale"], "format": "breakdown",
    },
    {
        "title": "Why my second rebuild worked when the first didn't — {team}",
        "body": "First attempt failed because of timeline acceleration. Second attempt: different patience threshold, better asset management, same ownership. What structurally changed at {team_record}.",
        "flair": "Rebuild", "angles": ["rebuild_mode"], "tags": ["rebuild", "postmortem"],
        "requires": ["team", "team_record"], "format": "postmortem",
    },
    {
        "title": "Asset accumulation without full tanking — is it possible?",
        "body": "{team} at {team_record} — not bad enough to tank, not good enough to compete. How to build draft capital, develop prospects, and stay competitive simultaneously.",
        "flair": "Rebuild", "angles": ["rebuild_mode", "trade_market"], "tags": ["rebuild", "trade"],
        "requires": ["team", "team_record"], "format": "discussion",
    },

    # ── WIN NOW / CONTENDER ───────────────────────────────────────────────

    {
        "title": "The contender window: how long is {team} actually good?",
        "body": "{name} at {age} with {years_remaining} on his deal. {team_record} now. When does the window close, and what's the maximum leverage point before it does?",
        "flair": "Win Now", "angles": ["win_now"], "tags": ["win_now"],
        "requires": ["name", "age", "years_remaining", "team_record", "team"], "format": "analytical",
    },
    {
        "title": "Deadline buy autopsy: what {trade_return} cost us long-term",
        "body": "Gave up {trade_asset} and a pick for a rental at {cap_hit}M. Didn't win the cup. Now accounting for the long-term cost to the pipeline. Was the swing worth taking?",
        "flair": "Win Now", "angles": ["win_now", "trade_market"], "tags": ["deadline", "win_now"],
        "requires": ["trade_return", "trade_asset", "cap_hit"], "format": "postmortem",
    },
    {
        "title": "Going for it: how to build a genuine cup contender at {team_record}",
        "body": "{cap_space}M in space, {name} at {overall} OVR, and a legitimate shot. The buy-now strategy, rental market approach, and what a real push looks like without blowing up the future.",
        "flair": "Win Now", "angles": ["win_now"], "tags": ["win_now", "deadline"],
        "requires": ["cap_space", "name", "overall", "team_record"], "format": "guide",
    },

    # ── GOALTENDING ───────────────────────────────────────────────────────

    {
        "title": "Goalie controversy: pulling {name} at {save_pct} SV% — right or wrong?",
        "body": "{gaa} GAA and {save_pct} SV% through {games_played} GP. Confidence at {confidence}. Backup numbers slightly better. When do you pull the trigger on a starter vs protect their confidence?",
        "flair": "Roster", "angles": ["goaltending"], "tags": ["goalie", "lineup"],
        "requires": ["name", "save_pct", "gaa", "games_played", "confidence"], "format": "discussion",
    },
    {
        "title": "Goaltending tandem strategy: the {name} decision tree",
        "body": "{name} at {cap_hit}M is the starter. {save_pct} SV% says starter, {shutouts} shutouts confirm it — but backup is cheaper and comparable. The tandem math nobody likes to do.",
        "flair": "Contracts", "angles": ["goaltending", "contract_battle"], "tags": ["goalie", "contract"],
        "requires": ["name", "cap_hit", "save_pct", "shutouts"], "format": "breakdown",
    },
    {
        "title": "Hot goalie playoff run: how much does {name}'s {save_pct} SV% actually matter?",
        "body": "In a real playoff run, goaltending variance peaks. {name} posted {save_pct} in the regular season. What's the realistic expectation, and how much is your window dependent on goaltending?",
        "flair": "Playoffs", "angles": ["goaltending", "win_now"], "tags": ["goalie", "playoffs"],
        "requires": ["name", "save_pct"], "format": "discussion",
    },

    # ── INJURY ────────────────────────────────────────────────────────────

    {
        "title": "{name}'s injury recovery: what the timeline actually looks like",
        "body": "{injury_type} with {games_missed} games projected. Confidence at {confidence} post-injury. How injury affects development trajectory, contract negotiations, and trade value simultaneously.",
        "flair": "Roster", "angles": ["injury_watch"], "tags": ["injury", "development"],
        "requires": ["name", "injury_type", "games_missed", "confidence"], "format": "breakdown",
    },
    {
        "title": "Injury in a contract year — the negotiation nightmare nobody prepares for",
        "body": "{name} going down with {injury_type} during his walk year at {cap_hit}M ask. Both sides now navigating incomplete information. How do you value a player you haven't seen healthy?",
        "flair": "Contracts", "angles": ["injury_watch", "contract_battle"], "tags": ["injury", "contract"],
        "requires": ["name", "injury_type", "cap_hit"], "format": "discussion",
    },
    {
        "title": "Lineup resilience: how deep does your roster need to be?",
        "body": "Lost {name} for {games_missed} games and {team_record} held. Or collapsed — share your data. What's the minimum organizational depth before one injury changes a season?",
        "flair": "Roster", "angles": ["injury_watch"], "tags": ["injury", "lineup"],
        "requires": ["name", "games_missed", "team_record"], "format": "discussion",
    },

    # ── MEDIA / REPUTATION ────────────────────────────────────────────────

    {
        "title": "Media manipulation 101: how {reporter}'s coverage shaped my season",
        "body": "{reporter} dropped {headline} mid-season with zero accuracy. Credibility: {rumor_source}. How rumor cycles actually move morale, trade value, and locker room dynamics — even when false.",
        "flair": "Media", "angles": ["media_spin"], "tags": ["media", "rumor"],
        "requires": ["reporter", "headline", "rumor_source"], "format": "breakdown",
    },
    {
        "title": "Franchise reputation: how '{franchise_rep}' label affects every future deal",
        "body": "Built a '{franchise_rep}' reputation over {term} seasons. Now measuring the compound cost in free agent pitches, agent relationships, and player willingness to extend. Real data.",
        "flair": "Culture", "angles": ["dynasty_legacy", "media_spin"], "tags": ["reputation", "meta"],
        "requires": ["franchise_rep", "term"], "format": "breakdown",
    },
    {
        "title": "The press conference that created a media narrative I'm still fighting",
        "body": "One honest answer about {name}'s role became {headline}. How media framing compounds across weeks when you can't course-correct without feeding more coverage.",
        "flair": "Media", "angles": ["media_spin"], "tags": ["media", "reputation"],
        "requires": ["name", "headline"], "format": "postmortem",
    },
    {
        "title": "Rumor credibility tiers: which sources to actually trust",
        "body": "Ranked every reporter and source by accuracy over {term} seasons. {reporter} is '{rumor_source}' credibility. How to weight information when you're operating on incomplete data.",
        "flair": "Meta", "angles": ["media_spin"], "tags": ["media", "rumor", "meta"],
        "requires": ["term", "reporter", "rumor_source"], "format": "guide",
    },

    # ── ANALYTICS ─────────────────────────────────────────────────────────

    {
        "title": "Analytics vs eye test: when I trusted the wrong signal on {name}",
        "body": "xGF at {xgf_pct}%, {ppg} PPG, but the tape said something was wrong. Or the tape said fine and the analytics said decline. Which metric saved the decision, which one lied?",
        "flair": "Analytics", "angles": ["slump_watch"], "tags": ["analytics", "slump"],
        "requires": ["name", "xgf_pct", "ppg"], "format": "postmortem",
    },
    {
        "title": "Expected goals model vs goals: the {name} over/underperformance case",
        "body": "{name} has {goals} goals on xG of {xgf_pct} expected. Sustainable or noise? How the model should change your extension offer at {cap_hit}M.",
        "flair": "Analytics", "angles": ["slump_watch", "contract_battle"], "tags": ["analytics", "contract"],
        "requires": ["name", "goals", "xgf_pct", "cap_hit"], "format": "breakdown",
    },
    {
        "title": "Special teams analytics: the {pp_pct}% power play problem",
        "body": "PP at {pp_pct}%, PK at {pk_pct}%. {team} is losing {wins} games per season purely to special teams. The personnel and system changes that actually move these numbers.",
        "flair": "Analytics", "angles": ["league_wire"], "tags": ["analytics", "coaching"],
        "requires": ["pp_pct", "pk_pct", "team", "wins"], "format": "breakdown",
    },
    {
        "title": "Usage metrics and ice time: are you deploying {name} correctly?",
        "body": "{name} at {overall} OVR in a {ppg} PPG role — but zone starts and deployment context say we're misusing him. What the usage data suggests about lineup optimization.",
        "flair": "Analytics", "angles": ["slump_watch"], "tags": ["analytics", "coaching"],
        "requires": ["name", "overall", "ppg"], "format": "breakdown",
    },

    # ── OWNERSHIP / LEGACY ────────────────────────────────────────────────

    {
        "title": "Ownership mandate: when to push back and when to comply",
        "body": "Owner wants playoffs in {term} years. My model says {term}+2. At {team_record}, who's right? The conversation, the compromise, and what happens when the mandate and the hockey decision conflict.",
        "flair": "Management", "angles": ["ownership_pressure"], "tags": ["owner", "rebuild"],
        "requires": ["term", "team_record"], "format": "discussion",
    },
    {
        "title": "{term}-season legacy audit: what this franchise actually built",
        "body": "{wins} playoff appearances, {losses} first-round exits, {wins} deep runs, {wins} cup finals. The honest accounting of {team}'s franchise arc and what the legacy wall actually says.",
        "flair": "Legacy", "angles": ["dynasty_legacy"], "tags": ["meta", "legacy"],
        "requires": ["term", "wins", "losses", "team"], "format": "breakdown",
    },
    {
        "title": "Retiring {name}'s number: what that moment actually means in dynasty mode",
        "body": "Drafted him. Developed him at {prior_overall} OVR. Won with him at {overall}. Now the conversation about legacy, retired numbers, and what franchise mode is actually trying to do.",
        "flair": "Legacy", "angles": ["dynasty_legacy"], "tags": ["retirement", "milestone"],
        "requires": ["name", "prior_overall", "overall"], "format": "narrative",
    },
    {
        "title": "Franchise identity formation: how {team} became what it is without choosing it",
        "body": "Never selected 'analytics-first org' from a menu. But {wins} decision patterns over {term} seasons produced exactly that identity. What your decisions say about your franchise philosophy.",
        "flair": "Legacy", "angles": ["dynasty_legacy"], "tags": ["identity", "culture", "meta"],
        "requires": ["team", "wins", "term"], "format": "breakdown",
    },
    {
        "title": "Stanley Cup run I didn't see coming — complete breakdown",
        "body": "{team} entered the playoffs at {league_rank} in the league with {team_record}. Everything that had to go right: goaltending, health, matchup luck, player performances. Full account.",
        "flair": "Playoffs", "angles": ["dynasty_legacy", "win_now"], "tags": ["playoffs", "milestone"],
        "requires": ["team", "league_rank", "team_record"], "format": "breakdown",
    },
    {
        "title": "The season everything collapsed: {team} {season} postmortem",
        "body": "Started {season} at {team_record} with real expectations. Ended with a rebuild. Injury, contract fallout, locker room split — cataloging every contributing factor.",
        "flair": "Legacy", "angles": ["dynasty_legacy"], "tags": ["postmortem", "meta"],
        "requires": ["team", "season", "team_record"], "format": "postmortem",
    },

    # ── PLAYOFFS ──────────────────────────────────────────────────────────

    {
        "title": "Playoff predictors: what actually separates winners at {team_record}",
        "body": "Regular season analytics vs playoff performance correlation. {name}'s character traits, goaltending variance from {name}'s {save_pct} SV%, experience factor — which variables actually predict success.",
        "flair": "Playoffs", "angles": ["win_now", "goaltending"], "tags": ["playoffs", "analytics"],
        "requires": ["team_record", "name", "save_pct"], "format": "breakdown",
    },
    {
        "title": "First-round exit autopsy: what cost {team} the series",
        "body": "{team_record} regular season, eliminated in {draft_round} games. Which injuries, matchup decisions, and lineup errors created the collapse. Full series breakdown.",
        "flair": "Playoffs", "angles": ["win_now", "league_wire"], "tags": ["playoffs", "postmortem"],
        "requires": ["team_record", "team", "draft_round"], "format": "postmortem",
    },
    {
        "title": "Playoff roster construction: what changes for the second season",
        "body": "{name} at {overall} OVR is excellent regular season. Playoff deployment is different. How do you build a 23-man roster for a 2-month war when regular season logic breaks down?",
        "flair": "Playoffs", "angles": ["win_now"], "tags": ["playoffs", "lineup"],
        "requires": ["name", "overall"], "format": "guide",
    },

    # ── META / PHILOSOPHY ─────────────────────────────────────────────────

    {
        "title": "10-year franchise patterns: what I learned playing {team} long-term",
        "body": "Tracked every major decision across {term} seasons at {team_record} peaks and valleys. Draft hit rate, contract efficiency, trade return accuracy, development environment ROI.",
        "flair": "Meta", "angles": ["dynasty_legacy"], "tags": ["meta", "guide"],
        "requires": ["team", "term", "team_record"], "format": "breakdown",
    },
    {
        "title": "Decision frameworks: how to handle incomplete information as a GM",
        "body": "You never have full information on {name}'s true potential, {prospect_name}'s ceiling, or whether {team_record} is real or noise. The mental models for making high-stakes decisions with uncertainty.",
        "flair": "Meta", "angles": ["rebuild_mode", "draft_board"], "tags": ["meta", "guide"],
        "requires": ["name", "prospect_name", "team_record"], "format": "guide",
    },
    {
        "title": "Risk tolerance calibration: how aggressive should you actually be?",
        "body": "Gave up {trade_asset} for {trade_return} at {team_record}. Was that appropriate risk for the timeline? Building a personal framework for knowing when to be bold vs conservative.",
        "flair": "Meta", "angles": ["trade_market", "rebuild_mode"], "tags": ["meta", "trade"],
        "requires": ["trade_asset", "trade_return", "team_record"], "format": "guide",
    },
    {
        "title": "The most underrated GM moves in dynasty mode",
        "body": "Not the blockbusters. The quiet depth signings at {cap_hit}M, the scout trust on {prospect_name}, the manager hire that changed development OVR curves. What doesn't get posted but matters.",
        "flair": "Meta", "angles": ["dynasty_legacy"], "tags": ["meta", "culture"],
        "requires": ["cap_hit", "prospect_name"], "format": "discussion",
    },
    {
        "title": "Share your biggest mistake and what it cost you long-term",
        "body": "Mine: gave {name} a {cap_hit}M x {term} deal based on one big season. {delta_overall} OVR drop next year. Dead cap for {years_remaining}. What's yours and what did you learn?",
        "flair": "Meta", "angles": ["dynasty_legacy"], "tags": ["meta", "postmortem"],
        "requires": ["name", "cap_hit", "term", "delta_overall", "years_remaining"], "format": "discussion",
    },
    {
        "title": "The dynasty mode decision that still haunts me — community confessional",
        "body": "I passed on {prospect_name} at {draft_pick}. He went {draft_round} picks later to {rival_team} and is now {prospect_overall} OVR. Community thread: what's your biggest draft regret?",
        "flair": "Meta", "angles": ["draft_board"], "tags": ["draft", "postmortem", "meta"],
        "requires": ["prospect_name", "draft_pick", "draft_round", "rival_team", "prospect_overall"], "format": "discussion",
    },
    {
        "title": "Full dynasty mode retrospective after {term} seasons at {team}",
        "body": "Started at {team_record}. {wins} wins later. The full arc — tank phase, rebuild phase, contend phase, win-now phase. Everything worth remembering about {team}'s franchise history.",
        "flair": "Legacy", "angles": ["dynasty_legacy"], "tags": ["meta", "legacy"],
        "requires": ["term", "team", "team_record", "wins"], "format": "breakdown",
    },
]


# ---------------------------------------------------------------------------
# Utility: render a template with context
# ---------------------------------------------------------------------------

def _has_value(ctx: Dict[str, Any], key: str) -> bool:
    """True when the context really has this value. 0 is a real value; None / "" are missing."""
    if key not in ctx:
        return False
    v = ctx[key]
    return v is not None and str(v).strip() != ""


def render_template(template: Dict[str, Any], ctx: Dict[str, Any]) -> Optional[str]:
    """
    Fill all {placeholder} tokens using ctx.
    Returns None if any required key is missing or empty.
    """
    requires: List[str] = list(template.get("requires") or [])
    for key in requires:
        if not _has_value(ctx, key):
            return None

    source = template.get("text") or template.get("title") or ""
    body   = template.get("body", "")

    # Every {placeholder} must resolve. A missing one used to be left in the text as a literal
    # "{key}" (or, elsewhere, silently rendered empty); now the template is simply not used.
    needed = set(re.findall(r"\{(\w+)\}", f"{source} {body}"))
    if any(not _has_value(ctx, key) for key in needed):
        return None

    def _fill(s: str) -> str:
        return re.sub(r"\{(\w+)\}", lambda m: str(ctx[m.group(1)]), s)

    if body:
        return f"{_fill(source)}\n\n{_fill(body)}"
    return _fill(source)


# ---------------------------------------------------------------------------
# Utility: filter template pool
# ---------------------------------------------------------------------------

def _angle_matches(template: Dict[str, Any], angle: str) -> bool:
    angles: List[str] = list(template.get("angles") or [])
    if not angles:
        return True
    return angle in angles or "league_wire" in angles


def filter_templates(
    pool: List[Dict[str, Any]],
    *,
    angle: str = "",
    ctx: Dict[str, Any],
    tag: str = "",
    tone: str = "",
    fmt: str = "",
    max_results: int = 0,
    shuffle: bool = False,
    rng: Any = None,
) -> List[Dict[str, Any]]:
    """
    Filter a pool by angle, tag, tone/format, and available context keys.
    Optionally shuffle and cap the result list.
    """
    out: List[Dict[str, Any]] = []
    for row in pool:
        if tag and tag not in list(row.get("tags") or []):
            continue
        if tone and row.get("tone") != tone:
            continue
        if fmt and row.get("format") != fmt:
            continue
        if angle and not _angle_matches(row, angle):
            continue
        requires: List[str] = list(row.get("requires") or [])
        if any(not _has_value(ctx, k) for k in requires):
            continue
        out.append(row)

    if shuffle:
        (rng or random.Random(f"tmpl|{angle}|{tag}|{tone}|{fmt}|{len(out)}")).shuffle(out)
    if max_results:
        out = out[:max_results]
    return out


# ---------------------------------------------------------------------------
# Utility: pick one random renderable template
# ---------------------------------------------------------------------------

def pick_one(
    pool: List[Dict[str, Any]],
    ctx: Dict[str, Any],
    *,
    angle: str = "",
    tag: str = "",
    tone: str = "",
) -> Optional[str]:
    """Return a single rendered template string, or None if nothing qualifies."""
    candidates = filter_templates(
        pool, angle=angle, ctx=ctx, tag=tag, tone=tone, shuffle=True, max_results=20
    )
    for candidate in candidates:
        rendered = render_template(candidate, ctx)
        if rendered:
            return rendered
    return None


# ---------------------------------------------------------------------------
# Utility: bulk render for a feed
# ---------------------------------------------------------------------------

def build_feed(
    pool: List[Dict[str, Any]],
    ctx: Dict[str, Any],
    *,
    angle: str = "",
    tag: str = "",
    max_results: int = 10,
) -> List[str]:
    """
    Return up to max_results rendered strings from a shuffled filtered pool.
    Skips templates that fail to render.
    """
    candidates = filter_templates(
        pool, angle=angle, ctx=ctx, tag=tag, shuffle=True
    )
    feed: List[str] = []
    for candidate in candidates:
        if len(feed) >= max_results:
            break
        rendered = render_template(candidate, ctx)
        if rendered:
            feed.append(rendered)
    return feed


# ---------------------------------------------------------------------------
# Utility: list all angles / tags that exist in a pool
# ---------------------------------------------------------------------------

def pool_angles(pool: List[Dict[str, Any]]) -> List[str]:
    seen: set = set()
    for row in pool:
        for a in list(row.get("angles") or []):
            seen.add(a)
    return sorted(seen)


def pool_tags(pool: List[Dict[str, Any]]) -> List[str]:
    seen: set = set()
    for row in pool:
        for t in list(row.get("tags") or []):
            seen.add(t)
    return sorted(seen)


# ---------------------------------------------------------------------------
# Utility: validate pool against placeholder registry
# ---------------------------------------------------------------------------

def validate_pool(pool: List[Dict[str, Any]]) -> List[str]:
    """
    Return a list of warnings for any {placeholder} tokens that are
    not registered in PLACEHOLDER_REGISTRY.
    """
    warnings: List[str] = []
    for i, row in enumerate(pool):
        source = (row.get("text") or row.get("title") or "") + (row.get("body") or "")
        for token in re.findall(r"\{(\w+)\}", source):
            if token not in PLACEHOLDER_REGISTRY:
                warnings.append(
                    f"Template #{i}: unknown placeholder {{{token!r}}} — add to PLACEHOLDER_REGISTRY"
                )
    return warnings


# ---------------------------------------------------------------------------
# Convenience exports
# ---------------------------------------------------------------------------

ALL_TWEET_TEMPLATES: List[TweetTemplate] = DYNASTY_TWEET_TEMPLATES + MEME_TWEET_TEMPLATES

ALL_POOLS: Dict[str, List[Dict[str, Any]]] = {
    "tweets":  ALL_TWEET_TEMPLATES,
    "dynasty_tweets": DYNASTY_TWEET_TEMPLATES,
    "meme_tweets": MEME_TWEET_TEMPLATES,
    "reddit":  REDDIT_THREAD_TEMPLATES,
}

__all__ = [
    "PLACEHOLDER_REGISTRY",
    "ANGLES",
    "TAGS",
    "DYNASTY_TWEET_TEMPLATES",
    "MEME_TWEET_TEMPLATES",
    "ALL_TWEET_TEMPLATES",
    "REDDIT_THREAD_TEMPLATES",
    "ALL_POOLS",
    "render_template",
    "filter_templates",
    "pick_one",
    "build_feed",
    "pool_angles",
    "pool_tags",
    "validate_pool",
]

# ---------------------------------------------------------------------------
# Event tweet bank (draft, free agency, trades / deadline, World Juniors)
# ---------------------------------------------------------------------------
# EVENT_TWEETS[angle][voice] -> templates. The feed picks the ANGLE from the facts
# (a pick ranked 20 spots higher than where he went is a "steal"; a goalie is a
# goalie), so a line never says something the sim didn't do. A template whose
# {slot} is missing for this event is skipped. Voices:
#   headline  media outlets / league wire       insider   reporters and analysts
#   beat      the club's beat writer            fan_up    happy fan of the club
#   fan_down  unhappy fan of the club           rival     other fanbases / neutrals
#   stats     numbers accounts                  meme      joke accounts

EVENT_TWEETS: Dict[str, Dict[str, List[str]]] = {}

EVENT_TWEETS["draft_first_overall"] = {
    "headline": [
        "FIRST OVERALL: The {team} select {name}, {posword}, {league}.",
        "{name} goes No. 1 to the {nick}. The face of the {draft_year} class has a home.",
        "It's official: {name} is the first pick of the {draft_year} draft. {city} has its franchise {posword}.",
        "The {nick} take {name} first overall. No surprise at the top of the board.",
    ],
    "insider": [
        "{abbr} never wavered on {name}. Teams calling about No. 1 got the same answer for two weeks: not available.",
        "{name} at No. 1 was the worst-kept secret in hockey. {grade} ceiling, {league} production, done.",
        "Spoke to a scout who has seen {last} 20+ times: 'Day-one top-six. The rest of the class is chasing him.'",
        "{abbr} had {last} ranked first on their board since the combine. The pick was in before the clock started.",
    ],
    "beat": [
        "{last} on going first: 'I want to win in {city}. That's it.' Rookie camp starts in two weeks.",
        "The {nick} have their cornerstone. Expect {last} on the opening-night roster unless camp goes sideways.",
    ],
    "fan_up": [
        "WE GOT {last_upper}. THE TANK WAS WORTH IT",
        "every loss last season just became worth it. welcome to {city}, {last}",
        "{name} in a {nick} sweater. I'm not crying, the arena is dusty",
        "they didn't overthink it. best player available, best player in the class. {last} it is",
        "ordering the {last} jersey before he's even off the stage",
    ],
    "rival": [
        "{abbr} lose for a year and get {last}. the lottery is a scam and I'm tired of pretending it isn't",
        "{last} to {abbr}. great, another reason to hate their power play for the next 15 years",
        "congrats to {abbr} on the generational talent. please trade him to us in 2035",
    ],
    "stats": [
        "{name} in his draft year: {stock_reason}. The {league} hasn't seen a No. 1 profile like this in a while.",
        "No. 1 picks since 2010 averaged 0.71 P/GP over their first three years. {last} is projected right in that band.",
    ],
    "meme": [
        "{last} walking up to the {abbr} table knowing he's carrying a franchise at 18",
        "{abbr} front office after picking {last}: 'we did a great job' (the ping pong balls did the job)",
    ],
}

EVENT_TWEETS["draft_top5"] = {
    "headline": [
        "With the {pickord} pick, the {team} select {name} ({pos}, {league}).",
        "{name} goes {pickord} to {abbr}. Another top-five {posword} off the board.",
        "{abbr} take {name} at No. {pick}. Board went chalk, and {last} lands where most had him.",
        "Top-five pick: {name}, {posword}, to the {nick}.",
    ],
    "insider": [
        "{abbr} had {last} and one other name. When the first went off the board, they didn't need the full clock.",
        "{last} at {pick} is right where the public board had him (No. {rank}). Safe pick, high floor.",
        "Hearing {abbr} took calls on {pick} but nobody came close to the price. They stayed and took {last}.",
        "Good pick for {abbr}. {last} plays a pro game already. Two years, maybe less.",
    ],
    "beat": [
        "{last} becomes the highest {abbr} pick at {posword} since the rebuild started. He'll be at development camp next week.",
        "Asked {last} about {city}: 'I've watched them since I was a kid.' Easy quote, but he meant it.",
        "The {nick} add {last} to a prospect pool that suddenly looks very real.",
    ],
    "fan_up": [
        "{last} at {pick}?? that's my guy. I had him top-three on my board",
        "love {last}. {posword} with a motor. GM didn't get cute",
        "top-five pick, top-five talent. no complaints from me tonight",
        "{last} is going to be a problem in two years. welcome to {city}",
    ],
    "fan_down": [
        "{last} is fine but we had a shot at a franchise player and took the safe one",
        "I wanted the other guy. {last} better prove me wrong",
    ],
    "rival": [
        "{abbr} got {last} at {pick}? that's a really good pick and I hate it",
        "watching {abbr} draft well is the worst part of this night",
    ],
    "stats": [
        "{last} draft-year line: {stock_reason}. Projects as a {grade} prospect by most models.",
        "Of the last 50 top-five picks, 41 played 200+ NHL games. {last} has the profile.",
    ],
    "meme": [
        "{last} hugging every member of his family and then two strangers in the stands",
    ],
}

EVENT_TWEETS["draft_steal"] = {
    "headline": [
        "STEAL ALERT: {name}, ranked No. {rank}, falls to {abbr} at {pick}.",
        "{name} slides {gap} spots past his ranking and the {nick} pounce at No. {pick}.",
        "The {team} land {name} at {pick}. Most boards had him top-{rank_cap}.",
        "Draft-night slide: {name} (No. {rank} on the public board) goes {pickord} to {abbr}.",
    ],
    "insider": [
        "No idea how {last} got to {pick}. Had him No. {rank}. {abbr} were laughing at their table.",
        "Teams passed on {last} for {posword}s ranked behind him. {abbr} will happily take the value.",
        "Talked to two scouts who had {last} in their top {rank_cap}. Both texted the same word when he went {pick}: 'wow.'",
        "{last} falling to {pick} is the story of the first round. {abbr} didn't trade up, didn't need to.",
        "There'll be some explaining in a few war rooms about {last}. {abbr} got a top-{rank_cap} talent at {pick}.",
    ],
    "beat": [
        "{abbr} had {last} rated much higher than {pick}. Their head scout called it 'the best moment of the weekend.'",
        "{last} said he wasn't sure when his name would come. {city} is glad it came at {pick}.",
        "The {nick} came in hoping someone would fall. {last} fell.",
    ],
    "fan_up": [
        "HOW DID {last_upper} FALL TO US. ranked {rank}, we took him {pick}. GM is a genius tonight",
        "{last} at {pick}. I've been refreshing his ranking for ten minutes to make sure I'm not dreaming",
        "every team that passed on {last} is going to regret it. thank you all",
        "biggest steal of the night and it's ours. {last} let's GO",
        "sometimes the board just gives you a gift. {last} at {pick}",
    ],
    "rival": [
        "how does {last} fall to {abbr}. 20 GMs need to be fired tonight",
        "our team took a guy ranked {gap} spots lower than {last}. I want to speak to a manager",
        "{abbr} getting {last} at {pick} is going to haunt this league",
    ],
    "stats": [
        "{last} went {gap} spots after his final ranking (No. {rank}, taken {pick}).",
        "Draft value check: a No. {rank} talent taken at {pick}. Historically that's worth a mid first in extra value.",
    ],
    "meme": [
        "{last} sitting in the stands watching {gap} teams pass on him like it's a group project",
        "every GM who passed on {last} tonight: 'we had a different player graded higher' (they did not)",
    ],
}

EVENT_TWEETS["draft_reach"] = {
    "headline": [
        "SURPRISE PICK: The {nick} take {name} at {pick}. He was ranked No. {rank}.",
        "{abbr} go off the board for {name} ({pos}, {league}) at No. {pick}.",
        "Draft-night curveball: {name}, ranked {rank}, goes {pickord} to {abbr}.",
    ],
    "insider": [
        "{abbr} had {last} much higher than the public board (No. {rank}). Their staff loved him at the combine.",
        "That's a reach on paper. {last} was No. {rank}. But {abbr} scouted the {league} heavily this year, so they saw something.",
        "{last} at {pick} surprised a few teams. One scout: 'Good player. Not at that number.'",
        "{abbr} could've traded down and still taken {last}. They didn't want to risk it.",
        "Bold from {abbr}. {last} ranked No. {rank} and goes {pick}. If he hits, nobody remembers the ranking.",
    ],
    "beat": [
        "{abbr} director of scouting on {last}: 'We don't draft off other people's lists.' He had him top-10 on theirs.",
        "{last} is a {posword} who fills the {need} hole. That's the logic, even if the ranking says otherwise.",
        "Asked about passing on higher-ranked players, the {nick} GM said {last}'s 'compete level' separated him.",
    ],
    "fan_up": [
        "people saying reach but our scouts watched {last} 30 times. trust the process",
        "rankings are made by people who watched highlights. {last} is going to be good",
    ],
    "fan_down": [
        "{last}?? at {pick}?? he was ranked {rank}. we could've traded down and got him plus a pick",
        "the best player on the board was RIGHT THERE and we took {last}. I need a minute",
        "another reach. same GM, same mistakes. {last} better be special",
        "ranked No. {rank} and we take him at {pick}. I'm logging off",
        "the board had three better players and we picked {last}. why do they keep doing this",
    ],
    "rival": [
        "{abbr} took {last} at {pick}?? thank you for leaving the guy we wanted",
        "{abbr} drafting {last} that high is the funniest thing that's happened all night",
        "{abbr} fans defending the {last} pick right now is a sight to behold",
    ],
    "stats": [
        "{last} went {gap} spots ahead of his final ranking (No. {rank}, taken {pick}).",
        "Players taken 15+ spots above their ranking reach 200 NHL games 31% of the time. Players taken near it: 44%.",
    ],
    "meme": [
        "{abbr} war room after the {last} pick: 'we're smarter than everyone' (the board is crying)",
        "{last} hearing his name at {pick} and checking his phone to make sure it wasn't a prank",
    ],
}

EVENT_TWEETS["draft_value"] = {
    "headline": [
        "Pick {pick}: The {team} select {name}, {posword}, {league}.",
        "{abbr} take {name} at No. {pick}. Ranked {rank}, right on schedule.",
        "{name} ({pos}, {nation}) is a {nick}. Taken {pickord}.",
        "With the {pickord} selection, {abbr} pick {name} of the {league}.",
    ],
    "insider": [
        "{last} at {pick} is fair value. Ranked {rank}, plays a {posword}'s game the pros like.",
        "{abbr} take the best player left on their board. {last} was in their tier since February.",
        "Solid pick. {last} doesn't have a flashy ceiling but there's very little bust in his game.",
        "{abbr} fill a {need} need with {last}. Board and need lined up at {pick}.",
        "Nothing fancy from {abbr}: {last} at {pick}, close to where he was ranked.",
    ],
    "beat": [
        "{last} heads back to the {league} next season. The {nick} see him as a two-to-three-year project.",
        "{abbr} add {last} to a pipeline that was thin at {posword}. That was the plan coming in.",
        "{last}'s dad was in the stands in a {nick} hat. They bought it this morning.",
    ],
    "fan_up": [
        "I like {last}. right player, right spot. no complaints",
        "{last} fills a hole. the board fell the right way for once",
        "good pick. not a home run, not a disaster, just a good hockey player",
        "{last} at {pick} is exactly the kind of pick a smart team makes",
    ],
    "fan_down": [
        "{last} is fine. I wanted someone with a higher ceiling",
        "solid pick I guess. I'll remember his name in four years",
    ],
    "rival": [
        "decent pick for {abbr}. annoying",
        "{last} to {abbr} makes sense. that's the most boring take I'll have tonight",
    ],
    "stats": [
        "{last}: {stock_reason}. Ranked No. {rank}, taken No. {pick}.",
    ],
    "meme": [
        "{last} doing the jersey-over-the-head thing and getting stuck for three full seconds",
    ],
}

EVENT_TWEETS["draft_goalie"] = {
    "headline": [
        "Goalie off the board: The {team} select {name} ({league}) at No. {pick}.",
        "{abbr} take the first netminder of the round: {name}, {nation}.",
        "{name} becomes a {nick} goaltending prospect, taken {pickord}.",
    ],
    "insider": [
        "{abbr} take {last}. Goalies are voodoo but this one has size, calm and a {grade} projection.",
        "{last} is a five-year project like every goalie, but {abbr} think he's their starter by the end of it.",
        "Goalie at {pick}? Some teams won't do it on principle. {abbr} clearly don't care. {last} is the guy they wanted.",
    ],
    "beat": [
        "The {nick} have been looking for a long-term answer in net. {last} is the bet.",
        "{last} grew up idolizing a {nick} goalie. He said so twice. Media relations is thrilled.",
    ],
    "fan_up": [
        "goalie of the future?? {last} let's go",
        "finally a real goalie prospect in the system. {last} you're our only hope (in five years)",
    ],
    "fan_down": [
        "a goalie at {pick}. we needed skaters. goalies take forever",
        "{last} might be good in 2032. I need help now",
    ],
    "rival": [
        "{abbr} drafting a goalie that high is a classic {fan} move",
    ],
    "stats": [
        "{last} in his draft year: {stock_reason}. Goalies taken in round {round} reach 100 NHL starts about 1 in 4 times.",
    ],
    "meme": [
        "{last}'s pads walking up to the stage two seconds before he does",
    ],
}

EVENT_TWEETS["draft_defence"] = {
    "headline": [
        "{abbr} add to the blue line: {name}, {league}, at No. {pick}.",
        "Defenceman {name} goes {pickord} to the {nick}.",
    ],
    "insider": [
        "{last} skates like a forward and defends like a vet. {abbr} love two-way D and they got one at {pick}.",
        "{abbr} have been short on young D for years. {last} is the long-term fix they wanted.",
        "{last} is a projectable {posword}: size, reach, a first pass that's already NHL quality.",
    ],
    "beat": [
        "The {nick} blue line was the oldest in the division. {last} is part of the plan to fix that.",
    ],
    "fan_up": [
        "we needed D badly and we got {last}. good night",
        "{last} on the blue line in three years with our young core. I'm excited",
    ],
    "fan_down": [
        "D-men take forever to develop. {last} won't help for years",
    ],
    "stats": [
        "{last}: {stock_reason}. Production like that from a {league} defenceman stands out.",
    ],
}

EVENT_TWEETS["draft_euro"] = {
    "headline": [
        "{abbr} dip into Europe: {name} ({nation}) taken {pickord}.",
        "{name} of the {league} goes to the {nick} at No. {pick}.",
        "European pick: {name}, {posword}, {nation}, to {abbr}.",
    ],
    "insider": [
        "{abbr} scouted the {league} heavily all season. {last} is the payoff. Expect him to stay overseas a year or two.",
        "{last} played against men in the {league} this year and held his own. That's why {abbr} took him at {pick}.",
        "Few teams saw {last} live as much as {abbr}. Their European staff pounded the table for him.",
    ],
    "beat": [
        "{last} speaks some English and said he'll take lessons this summer. The {nick} will let him develop at home.",
        "The {nick} hold {last}'s rights for years. No rush to bring him over.",
    ],
    "fan_up": [
        "{nation} pipeline strikes again. {last} is going to be a fan favourite",
        "love a European pick that's already playing pro hockey. {last} let's go",
    ],
    "fan_down": [
        "great, another guy we won't see in {city} for four years",
    ],
    "rival": [
        "{abbr} drafting from {nation} again. their scouts must have great frequent-flyer miles",
    ],
    "stats": [
        "{last} vs men in the {league}: {stock_reason}. That's a strong line for a draft-eligible player.",
    ],
}

EVENT_TWEETS["draft_chl"] = {
    "headline": [
        "{name}, a {posword} from the {league}, goes {pickord} to {abbr}.",
        "{abbr} add {league} {posword} {name} at No. {pick}.",
    ],
    "insider": [
        "{last} put up big numbers in the {league} ({stock_reason}). {abbr} bet on the production translating.",
        "{abbr} saw a lot of {last} in the {league} this year. They liked his compete in the playoffs.",
        "{last} drives play in the {league}. The question is pace at the next level; {abbr} think he has it.",
    ],
    "beat": [
        "{last} heads back to the {league} for another year. The {nick} like that he'll be the go-to guy there.",
    ],
    "fan_up": [
        "watched {last} in the {league} this year. he's legit. good pick",
        "{league} guys who produce usually figure it out. {last} is a good bet",
        "saw {last} live in the {league}. motor never stops. I like it",
    ],
    "stats": [
        "{last} ({league}): {stock_reason}. Taken No. {pick}, ranked No. {rank}.",
    ],
}

EVENT_TWEETS["draft_college"] = {
    "insider": [
        "{last} is headed to college next season. {abbr} can be patient. Four years of development, no contract clock.",
        "{abbr} take {last} out of the {league}. He's committed to play NCAA hockey and will take the long road.",
    ],
    "beat": [
        "{last} plans to play college hockey before signing. The {nick} are fine with that.",
    ],
    "fan_up": [
        "college route for {last} means we'll see a finished product. I like it",
    ],
    "fan_down": [
        "college guys sometimes walk to free agency. hope {last} actually signs with us",
    ],
}

EVENT_TWEETS["draft_risk"] = {
    "headline": [
        "{abbr} roll the dice on {name} at No. {pick}. Big talent, questions off the ice.",
        "{name}, a top-{rank_cap} talent with character concerns, goes {pickord} to {abbr}.",
    ],
    "insider": [
        "Teams were split on {last}. Elite talent, but interviews raised flags. {abbr} decided the upside was worth it.",
        "{last} fell because of off-ice questions, not ability. {abbr} did their homework and took him at {pick}.",
        "Several teams had {last} off their board entirely. {abbr} had him in their top 10.",
        "{abbr} spent a long time with {last} at the combine. They think the questions are overblown. We'll see.",
    ],
    "beat": [
        "Asked about {last}'s background, the {nick} GM said the club 'knows the person' and is comfortable.",
        "{abbr} will pair {last} with a veteran mentor at camp. That plan was discussed before the pick.",
    ],
    "fan_up": [
        "talent is talent. if {last} figures it out we just got a star at {pick}",
        "people said the same stuff about a lot of guys who turned out fine. I'm in on {last}",
    ],
    "fan_down": [
        "a character risk with our first pick. this front office loves drama",
        "{last} has the talent but I've read the reports. I'm nervous",
        "we had a clean, safe pick available and went with {last}. hope it doesn't blow up",
    ],
    "rival": [
        "{abbr} drafting {last} is going to be a storyline for years, one way or the other",
    ],
    "stats": [
        "{last} was ranked No. {rank} on talent alone. He went at {pick}. Teams priced in the risk.",
    ],
}

EVENT_TWEETS["draft_late_steal"] = {
    "headline": [
        "Round {round} value: {abbr} take {name}, ranked No. {rank}, at pick {pick}.",
        "{name} slides all the way to the {round_ord}. The {nick} grab him at No. {pick}.",
    ],
    "insider": [
        "{last} was a first-round talent on a lot of lists (No. {rank}). Going {pick} is a huge slide. {abbr} win the day.",
        "Best value pick of day two: {last} to {abbr} at {pick}. Ranked {rank}.",
        "{last} will tell you he's motivated. Ranked {rank}, taken {pick}. He knows the number.",
    ],
    "fan_up": [
        "{last} in the {round_ord}?! he was a first-rounder on every board I read",
        "day two GM magic. {last} at {pick}",
    ],
    "rival": [
        "how is {last} still available at {pick}. everyone is asleep",
    ],
    "stats": [
        "{last}: ranked {rank}, picked {pick}, a {gap}-spot slide. Players ranked top-32 who slide to round {round} make the NHL about half the time.",
    ],
}

EVENT_TWEETS["draft_traded_pick"] = {
    "headline": [
        "With the pick acquired from {via}, the {team} select {name}.",
        "{abbr} use the {via} pick (No. {pick}) on {name}, {posword}.",
    ],
    "insider": [
        "That's the pick {abbr} got from {via} in last year's trade. {last} is what that deal turns into.",
        "Remember the {via} trade? {abbr} just turned that pick into {last}.",
    ],
    "fan_up": [
        "thank you {via} for the pick. {last} looks great in our colours",
        "the trade with {via} keeps paying off. {last} let's go",
    ],
    "rival": [
        "{via} fans watching {abbr} take {last} with their pick. pain",
    ],
}

EVENT_TWEETS["draft_trade_up"] = {
    "headline": [
        "TRADE: {climber} move up from No. {from_pick} to No. {to_pick}, sending {paid} to {dropper}.",
        "Draft-floor deal: {climber} climb {moved} spots to {to_pick}. {dropper} collect {paid}.",
        "{climber} jump to No. {to_pick} in a deal with {dropper}.",
    ],
    "insider": [
        "{climber} had a target and weren't waiting. Jumped from {from_pick} to {to_pick} and paid {paid}.",
        "{dropper} had three names in a tier and were happy to slide to {from_pick} and add {paid}.",
        "That's the {climber} GM being aggressive again. His guy was going in the next few picks.",
        "{dropper} were open for business at {to_pick}. {climber} were the first to meet the price.",
    ],
    "fan_up": [
        "AGGRESSIVE. love it. go get your guy",
        "we moved up! whoever we're taking, I trust it",
    ],
    "fan_down": [
        "trading down again. I want players, not more picks in the {round_ord}",
        "we had a top pick and turned it into a lower one plus {paid}. hope it's worth it",
    ],
    "rival": [
        "{climber} paying {paid} to move up {moved} spots. bold",
    ],
    "stats": [
        "Pick-value check on the {climber}/{dropper} deal: {dropper} come out slightly ahead on paper.",
    ],
}

EVENT_TWEETS["draft_user_pick"] = {
    "beat": [
        "{last} met with the {nick} staff at the combine and said it 'felt different.' Now he's a {nick}.",
        "Development camp starts next week. {last} is on the plane tomorrow.",
        "First interview as a {nick}: {last} said he models his game after a few guys he watched growing up. Very calm on the mic.",
        "{last} becomes the newest {nick} prospect. The club sees him as a {posword} with real upside.",
    ],
    "insider": [
        "{abbr} management hasn't stopped smiling since the {last} pick. They had him higher than {pick}.",
    ],
}

EVENT_TWEETS["draft_round1_recap"] = {
    "headline": [
        "Round 1 is in the books. Biggest steal: {steal_name} to {steal_abbr}. Biggest surprise: {reach_name} to {reach_abbr}.",
        "First-round recap: {trades_n} trades, {d_n} defencemen, {g_n} goalies. {steal_name} the slide of the night.",
    ],
    "insider": [
        "Winners of night one: {steal_abbr}, who got {steal_name} far later than expected. Questionable: {reach_abbr} with {reach_name}.",
        "Round 1 takeaways: {d_n} D-men went in the first round, and {steal_name} fell further than anyone expected.",
    ],
    "meme": [
        "round 1 of the draft is over. 32 GMs think they won. at least 20 of them are wrong",
        "the draft is the only night every fanbase is happy for about 45 seconds",
    ],
    "stats": [
        "Round 1: {trades_n} pick trades, {euro_n} Europeans, {chl_n} CHL players, {d_n} defencemen, {g_n} goalies.",
    ],
}

EVENT_TWEETS["fa_star"] = {
    "headline": [
        "BIGGEST DEAL OF FREE AGENCY: {name} signs with the {team}. {years} years, {aav} per season.",
        "{name} to {city}. The top free agent on the market picks the {nick}: {years}x{aav}.",
        "{abbr} land the prize of free agency: {name}, {total} total.",
    ],
    "insider": [
        "{name} had at least four offers within a million of each other. Picked {abbr} for fit and term.",
        "Final numbers on {last}: {years} years, {aav} AAV, {total} total. {abbr} were aggressive from the first call.",
        "{abbr} made {last} their top target in June. The pitch included a top-line role and a full no-move.",
        "This is the one {abbr} needed. {last} changes how their lineup looks on day one.",
    ],
    "beat": [
        "{last} was on the phone with the {nick} coach twice this week. The role sold him.",
        "The {nick} haven't landed a free agent like {last} in years. This is a signal from ownership.",
        "Opening statement from {last}: 'I want to win in {city}. I think we can do it now.'",
    ],
    "fan_up": [
        "{last_upper} IS A {nick_upper}. we're a real team now",
        "{aav} a year for {last} is the best money this franchise has spent in a decade",
        "my group chat has not stopped since the {last} news. what a day",
        "free agents finally want to come to {city}. {last} is the proof",
    ],
    "fan_down": [
        "{years} years for a {age}-year-old. the back half of this deal is going to hurt",
        "love the player, terrified of the {total} commitment",
    ],
    "rival": [
        "{last} chose {abbr}?? over us?? what do they have that we don't. oh. a contender",
        "{abbr} buying {last} for {total}. some teams draft and develop, some teams shop",
    ],
    "stats": [
        "{last} is the {age}-year-old top free agent. Players his age on {years}-year deals keep about 85% of their value through year three.",
    ],
    "meme": [
        "{abbr} cap analyst after the {last} signing: 'we'll figure it out'",
    ],
}

EVENT_TWEETS["fa_bargain"] = {
    "headline": [
        "{abbr} sign {name} for {aav}. One of the better value deals of the summer.",
        "{name} signs with the {nick}: {term}, {aav} AAV.",
    ],
    "insider": [
        "{abbr} got {last} well under market. Several teams expected him north of {aav}.",
        "Value deal: {last} at {aav}. He wanted the role in {city} more than the money.",
        "{last} took less to sign with {abbr}. That doesn't happen often, and it helps their cap a lot.",
    ],
    "beat": [
        "{last} at {aav} gives the {nick} room for another move. The GM hinted as much.",
    ],
    "fan_up": [
        "{last} for {aav}?? that's a steal. GM cooked",
        "this is how you build a contender. good players on good contracts. {last} at {aav}",
        "{aav} for {last} is the best contract we've signed in years",
    ],
    "rival": [
        "how did {abbr} get {last} that cheap. our GM paid more for a fourth-liner",
    ],
    "stats": [
        "{last} ({ovr} OVR) at {aav}: one of the lowest cap hits for a player in his tier this summer.",
    ],
}

EVENT_TWEETS["fa_overpay"] = {
    "headline": [
        "{abbr} sign {name}: {years} years, {aav} per season.",
        "{name} cashes in with the {nick}: {total} over {years} years.",
    ],
    "insider": [
        "That's a big number for {last}. {abbr} were bidding against themselves by the end, per a source.",
        "{last} at {aav} is above where most teams valued him. {abbr} needed a {posword} and paid for it.",
        "Rival exec on {last}'s deal: 'Good for him. Wouldn't have gone close.'",
    ],
    "beat": [
        "The {nick} GM defended the {last} contract: 'You pay for the role, not the stat line.'",
    ],
    "fan_up": [
        "people complaining about the money. {last} fills a need. it's not our money",
    ],
    "fan_down": [
        "{aav} for {last}?? we just paid a middle-six player like a star",
        "{years} years of {last} at {aav}. this contract is going to be a buyout candidate",
        "the cap space we just burned on {last}... I need to lie down",
        "{total} for {last}. somebody please take the credit card away from our GM",
    ],
    "rival": [
        "thank you {abbr} for taking that {last} contract off the market",
        "{abbr} paying {last} {aav} resets the market for every player we need to re-sign. great",
    ],
    "stats": [
        "{last} ({ovr} OVR) at {aav}: above the market rate for his tier this summer.",
    ],
    "meme": [
        "{last}'s agent leaving the {abbr} office after closing that deal",
    ],
}

EVENT_TWEETS["fa_vet_term"] = {
    "insider": [
        "{years} years for a {age}-year-old {posword}. {abbr} are betting on him aging well.",
        "{last} gets term at {age}. Front-loaded, per source, so it's buyout-friendly later.",
    ],
    "fan_up": [
        "{last} is still really good. I'll worry about the last two years later",
    ],
    "fan_down": [
        "{last} will be {end_age} at the end of this deal. this one will age badly",
        "{years} years for a {age}-year-old. we've seen this movie before",
    ],
    "rival": [
        "{abbr} giving {last} {years} years at {age} is a future buyout and everyone knows it",
    ],
    "stats": [
        "{posword}s aged {age}+ on deals of {years}+ years: about half lose a full tier by the final season.",
    ],
}

EVENT_TWEETS["fa_prove_it"] = {
    "headline": [
        "{name} signs a one-year, {aav} deal with the {nick}.",
    ],
    "insider": [
        "Prove-it deal for {last}: one year, {aav}. He bets on himself and hits the market again next summer.",
        "{last} wanted term but the market didn't bite. One year with {abbr} to reset his value.",
    ],
    "fan_up": [
        "one year, no risk. if {last} plays well we re-sign him, if not we move on. good business",
    ],
    "fan_down": [
        "one-year deals are fine but I want a long-term plan",
    ],
    "stats": [
        "One-year deals for players {age} and under: about 40% sign for more money the next summer.",
    ],
}

EVENT_TWEETS["fa_contender_add"] = {
    "insider": [
        "{abbr} are all in. Adding {last} at {aav} says they think the window is now.",
        "{last} chose a contender. {abbr} can offer what rebuilding teams can't: a real shot at a ring.",
    ],
    "beat": [
        "{last} said winning was 'the only thing on the list.' The {nick} are coming off a long playoff run.",
    ],
    "fan_up": [
        "{last} is the piece we were missing. cup or bust this year",
        "contender move. add {last} and go for it",
    ],
    "rival": [
        "{abbr} keep adding. {last} is going to make them even more annoying in the playoffs",
    ],
}

EVENT_TWEETS["fa_rebuild_vet"] = {
    "insider": [
        "{abbr} add {last} as a veteran presence. Don't be shocked if he's flipped at the deadline for a pick.",
        "Classic rebuild signing: {last} on a short deal, plays big minutes, gets traded to a contender in March.",
    ],
    "fan_up": [
        "{last} will help the young guys. good mentor signing",
    ],
    "fan_down": [
        "why are we signing a vet in a rebuild. play the kids",
        "{last} is going to be a deadline trade chip. we all know it",
    ],
}

EVENT_TWEETS["fa_goalie"] = {
    "headline": [
        "Goalie market moves: {name} signs with the {team} ({years}x{aav}).",
    ],
    "insider": [
        "{abbr} solve the crease with {last}. Their goaltending was the weak spot last season.",
        "{last} gets {years} years. Goalie deals that long are rare, so {abbr} clearly see him as the starter.",
    ],
    "fan_up": [
        "a real goalie!! {last} in net is a massive upgrade",
        "{last} gives us a chance every night. best signing of the summer",
    ],
    "fan_down": [
        "paying a goalie {aav}... goalies are voodoo. hope {last} is the exception",
    ],
    "stats": [
        "{last} ({ovr} OVR) is a clear upgrade on what {abbr} had in net last season.",
    ],
}

EVENT_TWEETS["fa_depth"] = {
    "headline": [
        "{abbr} add depth: {name} signs for {aav}.",
        "Depth signing: {name} to the {nick}, {term}.",
    ],
    "insider": [
        "{abbr} round out the bottom six with {last}. Cheap, useful, kills penalties.",
        "{last} to {abbr} at {aav}. Fourth-line minutes, maybe a PK role.",
    ],
    "fan_up": [
        "{last} is a solid depth piece. every team needs these guys",
    ],
    "fan_down": [
        "{last}? that's our big move? ok",
    ],
}

EVENT_TWEETS["fa_user_signing"] = {
    "beat": [
        "The {nick} land {last}. GM on the move: 'He was our top target at the position.'",
        "{last} will wear a {nick} sweater at camp. {years} years, {aav} AAV. The GM called it 'the right fit.'",
        "{last} becomes the {nick}'s {ordinal_signing} signing of the summer. The roster is taking shape.",
    ],
}

EVENT_TWEETS["fa_day1"] = {
    "headline": [
        "FREE AGENCY DAY 1: {count} players signed. {top_name} the biggest name off the board.",
        "{count} signings on the first day of free agency. {busiest} the busiest team.",
    ],
    "insider": [
        "Wild first day. {count} deals done. {busiest} were the most active team; {top_name} the biggest contract.",
        "Day-one market: prices ran hot early. {top_name} set the tone.",
    ],
    "meme": [
        "every GM at noon on July 1 with a fax machine and a dream",
        "free agency day 1: 30 teams overpay, 2 teams wait. the 2 teams are always right",
    ],
    "stats": [
        "Day 1 of free agency: {count} signings, {total_money} committed.",
    ],
}

# Trades. fan_up / fan_down are the club that gets the headline player ("buyer");
# seller_up / seller_down are the club that sends him away.

EVENT_TWEETS["trade_rental"] = {
    "headline": [
        "RENTAL: {buyer} acquire {name} from {seller}. His contract expires this summer.",
        "{name} heads to the {buyer_nick} for the stretch run. {seller} get {got}.",
        "Deadline rental: {name} ({posword}, {cap}) to {buyer}.",
    ],
    "insider": [
        "{buyer} add {last} for the playoff push. Pure rental; he's UFA in July.",
        "{seller} were never re-signing {last}. Getting {got} back for an expiring deal is good business.",
        "{last} goes from a team out of the race to a contender. {buyer} paid {got}.",
        "Rental market set: {last} cost {buyer} {got}.",
    ],
    "beat": [
        "{last} found out mid-practice. Cleared his stall and said goodbye to the trainers. Classy exit.",
        "{seller} GM on moving {last}: 'He gave us everything. He deserves a chance to win.'",
    ],
    "fan_up": [
        "{last} for the playoff run! this is a GOING FOR IT move",
        "we needed a {posword} and got one of the best rentals on the market. {last} welcome",
        "rental or not, {last} makes us better right now. I'm in",
    ],
    "fan_down": [
        "{got} for a rental? that's a lot for a few months of {last}",
    ],
    "seller_up": [
        "{got} for a guy who was walking in July? I'll take that every time",
        "sad to see {last} go but this is the right move. he was a UFA",
    ],
    "seller_down": [
        "that's it? {got} for {last}? we should've held out for more",
    ],
    "rival": [
        "{buyer} keep loading up. {last} is going to be a problem in round one",
    ],
    "stats": [
        "{last} this season: {line}. He's the best expiring {posword} moved so far.",
    ],
}

EVENT_TWEETS["trade_haul"] = {
    "headline": [
        "{seller} sell: {name} to {buyer} for a package including {got}.",
        "{buyer} pay up for {name}. {seller} receive {got}.",
    ],
    "insider": [
        "That's a real haul for {seller}: {got} for {last}. They wanted a first and got one.",
        "{buyer} paid the price. {last} wasn't cheap, but they think he's the missing piece.",
        "{seller} have now moved {sold_n} veterans this month. The rebuild is official.",
    ],
    "fan_up": [
        "we gave up a lot but {last} is a difference-maker. worth it",
        "picks are lottery tickets. {last} is a sure thing. good trade",
    ],
    "fan_down": [
        "{got}?? that's our future. hope {last} wins us something",
    ],
    "seller_up": [
        "the rebuild got a massive boost today. {got} for {last}. thank you for everything {last}",
        "GM finally pulled the trigger. {got} is a great return",
    ],
    "seller_down": [
        "picks don't score goals. we just traded our best {posword}",
        "another rebuild. how many is this now",
    ],
    "rival": [
        "{buyer} emptied the cupboard for {last}. bold. let's see if it works",
    ],
    "stats": [
        "{last} this season: {line}. {buyer} gave up {picks_n} pick(s) in the deal.",
    ],
}

EVENT_TWEETS["trade_blockbuster"] = {
    "headline": [
        "BLOCKBUSTER: {name} traded to the {buyer_team}.",
        "Stunner: {seller} trade {name} to {buyer}.",
        "{name} is on the move. {buyer} land a star, {seller} get {got}.",
    ],
    "insider": [
        "Biggest trade of the season. {last} to {buyer}. Talks started weeks ago and heated up in the last 48 hours.",
        "{buyer} had been on {last} since the summer. They finally found the price: {got}.",
        "Huge move. {last} is a top-line {posword} and {buyer} got him with {yrs} left on his deal.",
        "{seller} got the young assets they wanted. {buyer} got the star. Everybody's GM is on the phone now.",
    ],
    "beat": [
        "Stunned room after practice. {last} was a leader here. Several teammates declined to speak.",
        "{last} called it 'the hardest phone call of my career.' He thanked the fans twice.",
    ],
    "fan_up": [
        "WE GOT {last_upper}. I REPEAT. WE GOT {last_upper}",
        "{last} is ours. I have to sit down",
        "the GM made a franchise-changing move. {last} in our colours. what a day",
        "{last} jersey bought. no regrets. let's win a cup",
    ],
    "fan_down": [
        "{last} is great but we gave up {got}. this better work",
    ],
    "seller_up": [
        "hate losing {last} but {got} is a franchise-level return",
    ],
    "seller_down": [
        "they traded {last}. I don't even know what to say",
        "{last} was the reason I watched this team. today hurts",
        "the face of the franchise, gone for {got}. I'm sick",
    ],
    "rival": [
        "{last} to {buyer} changes the whole conference. great. just great",
        "watching {buyer} add {last} while our GM is on vacation",
    ],
    "stats": [
        "{last} this season: {line}. He was {seller}'s leading scorer.",
        "{last} carries {cap} for {yrs}. {buyer} absorb all of it.",
    ],
    "meme": [
        "{seller} fans refreshing the trade tracker hoping it's fake",
    ],
}

EVENT_TWEETS["trade_hockey"] = {
    "headline": [
        "Hockey trade: {buyer} and {seller} swap players. {name} heads to {buyer}.",
        "{buyer} acquire {name}; {seller} get {got}.",
    ],
    "insider": [
        "Classic hockey trade. Both teams fill a need. {buyer} needed a {posword}, {seller} needed {got}.",
        "Change-of-scenery deal. {last} and {got} both get a fresh start.",
        "{buyer} and {seller} have been talking since the fall. Even swap, both sides happy.",
    ],
    "fan_up": [
        "{last} fills exactly the hole we had. like this trade a lot",
        "change of scenery could unlock {last}. good gamble",
    ],
    "fan_down": [
        "we gave up {got} for {last}? feels like a lateral move",
    ],
    "seller_up": [
        "{got} is exactly what we needed. good trade",
    ],
    "seller_down": [
        "{last} was good for us. hope {got} is worth it",
    ],
    "rival": [
        "fair trade honestly. both teams did fine. boring",
    ],
}

EVENT_TWEETS["trade_cap"] = {
    "headline": [
        "Cap move: {seller} send {name} ({cap}) to {buyer}.",
        "{seller} clear {cap} by moving {name} to {buyer}.",
    ],
    "insider": [
        "This one is about cap space. {seller} needed room and {buyer} had it.",
        "{buyer} take on {last}'s {cap} and get paid in assets for doing it.",
        "{seller} clear {cap}. Expect a bigger move from them before the deadline.",
    ],
    "fan_up": [
        "free assets for taking a contract. smart business",
    ],
    "seller_up": [
        "{cap} off the books. now go make a real move",
    ],
    "seller_down": [
        "we just paid to dump {last}. that's on whoever signed him",
    ],
    "rival": [
        "{seller} paying {buyer} to take {last}. love to see a cap disaster",
    ],
    "stats": [
        "{last}: {cap} for {yrs}. That's the money {seller} just cleared.",
    ],
}

EVENT_TWEETS["trade_retained"] = {
    "insider": [
        "{seller} keep {retain} of {last}'s salary. That's what made the deal fit under the {buyer} cap.",
        "Retention was the key: {seller} eat {retain} of {last}. {buyer} pay about half.",
    ],
    "fan_up": [
        "{seller} retaining {retain}? we got {last} at a discount. love it",
    ],
    "stats": [
        "With {retain} retained, {last} counts much less against the {buyer} cap through the end of his deal.",
    ],
}

EVENT_TWEETS["trade_picks"] = {
    "headline": [
        "Pick swap: {buyer} and {seller} trade draft picks.",
    ],
    "insider": [
        "Pick-for-pick move between {buyer} and {seller}. Somebody has a target in mind.",
    ],
    "rival": [
        "a pick swap. thrilling. call me when someone trades a player",
    ],
}

EVENT_TWEETS["trade_user_buy"] = {
    "beat": [
        "The {buyer_nick} GM on adding {last}: 'We think this group can do something special. He helps us now.'",
        "{last} lands tomorrow and could play next game. The {buyer_nick} have him on the second line in practice notes.",
        "{buyer_nick} bet on this season. {last} is the clearest sign yet.",
    ],
}

EVENT_TWEETS["trade_user_sell"] = {
    "beat": [
        "The {seller_nick} GM on moving {last}: 'Hard decision. Right decision for where we're going.'",
        "{last} said goodbye in the room this afternoon. The {seller_nick} got {got}.",
        "The {seller_nick} turn {last} into future assets. More could follow.",
    ],
}

# Deadline week (the feed adds these on top of the trade posts above).
EVENT_TWEETS["deadline_trade"] = {
    "insider": [
        "{days_left} day(s) to the deadline and {buyer} strike first: {last} is theirs.",
        "Deadline clock: {buyer} land {last} with {days_left} day(s) left. Pressure moves to the other contenders.",
        "{seller} officially sellers with {days_left} day(s) to go. {last} gone, more could follow.",
    ],
    "rival": [
        "{buyer} just got {last}. our GM better be on the phone right now",
        "contenders loading up for the deadline and we're... watching",
    ],
    "meme": [
        "{seller} GM's phone on deadline week",
        "every fanbase refreshing the insider's timeline like it's a stock ticker",
    ],
}

EVENT_TWEETS["deadline_countdown_week"] = {
    "headline": [
        "ONE WEEK to the trade deadline. Contenders are calling; sellers are listening.",
        "Seven days to the deadline. {sellers_n} teams are more than 8 points out of a playoff spot.",
    ],
    "insider": [
        "A week out. Hearing the rental market is slow, but that changes fast. {top_seller} are taking calls on everyone.",
        "Deadline week starts now. {top_seller} are the team to watch as sellers; {top_buyer} the most aggressive buyer.",
        "Teams are lining up for {hot_name}. {hot_team} want a first and a top prospect.",
    ],
    "fan_up": [
        "deadline week. please GM. one more piece. I'm begging",
    ],
    "fan_down": [
        "sell everything that isn't nailed down. deadline week is our draft",
    ],
    "meme": [
        "trade deadline week: when every rumour is true for exactly 15 minutes",
        "me refreshing the trade tracker every 4 minutes for 7 days",
    ],
}

EVENT_TWEETS["deadline_countdown_eve"] = {
    "headline": [
        "Trade deadline is TOMORROW. {trades_n} trades so far this week.",
        "24 hours to go. {trades_n} deals done this week, more coming.",
    ],
    "insider": [
        "Phones are hot tonight. Expect {top_seller} to be busy tomorrow. {hot_name} is the biggest name still in play.",
        "Last night before the deadline. Contenders are asking about {hot_name}. {hot_team} want a first-round pick plus.",
        "Hearing several deals are close and will be done in the morning. Big day tomorrow.",
    ],
    "meme": [
        "GMs going to bed tonight knowing tomorrow is the only day of the year they can't procrastinate",
    ],
}

EVENT_TWEETS["deadline_day_open"] = {
    "headline": [
        "IT'S TRADE DEADLINE DAY. The clock runs out at 3 p.m. ET.",
        "Deadline day is here. {trades_n} trades this week so far. Who's next?",
    ],
    "insider": [
        "Deadline day. {hot_name} is the biggest name on the market. {top_buyer} are among the teams calling.",
        "Morning of the deadline: calls between contenders and {top_seller} are picking up.",
    ],
    "fan_up": [
        "deadline day!! GM please don't be quiet today",
    ],
    "meme": [
        "trade deadline day: the Super Bowl for people who love cap spreadsheets",
        "insiders today: 'hearing things' x200",
    ],
}

EVENT_TWEETS["deadline_day_close"] = {
    "headline": [
        "The trade deadline has passed. {trades_n} trades this week. Biggest name moved: {top_moved}.",
        "Deadline over. {trades_n} deals this week. {busiest} the busiest team.",
    ],
    "insider": [
        "Deadline recap: {trades_n} trades this week. {busiest} were the most active. {top_moved} the headline.",
        "Quieter than expected at the buzzer, but {top_moved} moved, and that changes the race.",
        "Winners of the deadline, early view: {busiest}. The rental market cost a lot this year.",
    ],
    "fan_up": [
        "happy with our deadline. made the team better without selling the future",
    ],
    "fan_down": [
        "that's it? the deadline came and went and we did nothing meaningful",
        "GM sat on his hands. same roster as yesterday. great",
    ],
    "meme": [
        "the trade deadline ends and every fanbase immediately becomes cap experts for July 1",
    ],
    "stats": [
        "Deadline week: {trades_n} trades, {players_n} players moved, {picks_n} draft picks changed hands.",
    ],
}

# World Juniors. {winner}/{loser} are country names, {score} is "5-2".

EVENT_TWEETS["wjc_result"] = {
    "headline": [
        "WJC {round_name}: {winner} {wg}, {loser} {lg}.",
        "Final from {venue}: {winner} beat {loser} {score}.",
        "{winner} take care of {loser}, {score}, at the World Juniors.",
    ],
    "insider": [
        "{winner} controlled this one. {loser} couldn't get out of their own zone for long stretches.",
        "Solid result for {winner}, {score}. Their depth showed in the third.",
    ],
    "fan_up": [
        "{winner} win! {score}. this team is fun to watch",
        "that's how you play a tournament game. {winner} {score}",
    ],
    "rival": [
        "{loser} need to be better than that. {score} isn't good enough at this tournament",
    ],
}

EVENT_TWEETS["wjc_blowout"] = {
    "headline": [
        "LOPSIDED: {winner} rout {loser} {score} at the World Juniors.",
        "{winner} roll {loser}, {score}. It was over after 20 minutes.",
    ],
    "insider": [
        "Mismatch. {winner} outshot {loser} by a wide margin. Tournament format puts these games in the schedule every year.",
        "{winner} name their score against {loser}, {score}. The tougher tests come in the knockout round.",
    ],
    "fan_up": [
        "{score}!!! {winner} put on a show",
        "goal parade for {winner}. {score}. give the backups some ice time",
    ],
    "rival": [
        "{loser} goalie deserves a medal just for surviving that",
    ],
    "meme": [
        "{loser} at the second intermission: 'we just need nine goals'",
        "the {loser} goalie seeing the shot clock at {winner_shots}",
    ],
    "stats": [
        "{winner} {score} over {loser}. Shots: {winner_shots}-{loser_shots}.",
    ],
}

EVENT_TWEETS["wjc_upset"] = {
    "headline": [
        "UPSET: {winner} stun {loser} {score} at the World Juniors.",
        "Shock at the WJC: {loser} fall to {winner}, {score}.",
    ],
    "insider": [
        "Big upset. {loser} came in as one of the favourites. {winner} defended well and got a big game in goal.",
        "{winner} goalie stole this one. {loser} outshot them and lost anyway. That's this tournament.",
        "{loser} have some answering to do. Losing to {winner} wasn't in anyone's plan.",
    ],
    "fan_up": [
        "WHAT A WIN. {winner} beat {loser}!!! remember this one",
        "nobody gave us a chance against {loser}. {score}. incredible",
    ],
    "rival": [
        "{loser} just lost to {winner}. hockey is the best sport in the world",
        "{loser} fans have gone very quiet tonight",
    ],
    "meme": [
        "{loser} coach watching the replay of this game until 4 a.m.",
    ],
}

EVENT_TWEETS["wjc_overtime"] = {
    "headline": [
        "OVERTIME at the WJC: {winner} edge {loser} {score}.",
        "{winner} win it in extra time over {loser}, {score}.",
    ],
    "insider": [
        "What a game. {winner} and {loser} needed extra time, and the tournament gets the game it needed.",
        "Overtime winner for {winner}. Both teams left everything on the ice.",
    ],
    "fan_up": [
        "OVERTIME WINNER!!! {winner} I love you",
        "my heart can't take tournament overtime. {winner} WIN",
    ],
    "rival": [
        "{loser} fans in shambles after that OT",
    ],
}

EVENT_TWEETS["wjc_shutout"] = {
    "headline": [
        "SHUTOUT: {winner} blank {loser} {score}.",
    ],
    "insider": [
        "{winner} goalie was perfect against {loser}. Every save looked easy, which is the sign of a good one.",
    ],
    "fan_up": [
        "shutout!! our goalie is a wall. {score}",
    ],
}

EVENT_TWEETS["wjc_star"] = {
    "headline": [
        "{star} ({star_country}) with {star_line} in a {score} win over {loser}.",
        "Star turn: {star} leads {winner} with {star_line}.",
    ],
    "insider": [
        "{star} was the best player on the ice: {star_line}. Scouts in the building took notice.",
        "{star} ({star_line}) is having a tournament. His draft stock is moving up.",
        "{star} with {star_line} tonight. {winner} go as he goes.",
    ],
    "fan_up": [
        "{star_last} is unreal. {star_line}. future NHL star",
        "{star_last} took over the game. {star_line}. what a player",
    ],
    "stats": [
        "{star}: {star_line} vs {loser}. One of the best single-game lines of the tournament.",
    ],
}

EVENT_TWEETS["wjc_star_rights"] = {
    "insider": [
        "{star_rights} prospect {star} with {star_line} tonight. They have to be thrilled with his tournament.",
        "{star} ({star_rights} pick) keeps rising. {star_line} against {loser}.",
    ],
    "beat": [
        "{star_rights} development staff in the building to watch {star}. He gave them {star_line}.",
    ],
    "fan_up": [
        "our prospect {star_last} is DOMINATING the World Juniors. {star_line}",
        "{star_last} at the WJC is the reason I'm excited about our future",
    ],
}

EVENT_TWEETS["wjc_user_prospect"] = {
    "beat": [
        "{user_nick} prospect {up_name} with {up_line} for {up_country} today.",
        "Good day for {user_nick} prospect {up_name} at the WJC: {up_line}.",
    ],
    "fan_up": [
        "{up_last} with {up_line} at the WJC!! our prospect pool is better than people think",
        "watching our prospects at the World Juniors is my favourite part of the holidays. {up_last} {up_line}",
    ],
}

EVENT_TWEETS["wjc_elimination"] = {
    "headline": [
        "{loser} are OUT. {winner} win the {round_name}, {score}.",
        "Tournament over for {loser}. {winner} advance with a {score} win.",
    ],
    "insider": [
        "Tough exit for {loser}. They had the talent; {winner} had the better plan.",
        "{loser} go home early. That'll be a long flight.",
    ],
    "fan_up": [
        "{winner} move on!! {score}. medal round here we come",
    ],
    "rival": [
        "{loser} out in the {round_name}. the federation will want answers",
        "{loser} fans on the way home tonight. no medal this year",
    ],
}

EVENT_TWEETS["wjc_gold"] = {
    "headline": [
        "GOLD: {gold} are the World Junior champions!",
        "{gold} win gold. {silver} take silver, {bronze} bronze.",
        "World Junior champions: {gold}. Tournament MVP: {mvp} ({mvp_line}).",
    ],
    "insider": [
        "{gold} earned it. Best team of the tournament from start to finish. {mvp} was the difference.",
        "{mvp} wins MVP ({mvp_line}). His draft and development stock just went up a tier.",
        "{silver} gave it everything in the final. Silver will sting for a while.",
    ],
    "fan_up": [
        "GOLD!!! {gold} WORLD JUNIOR CHAMPIONS",
        "{mvp_last} is a national hero. what a tournament",
    ],
    "rival": [
        "congrats to {gold}. see you next year",
        "{silver} so close. silver hurts more than bronze",
    ],
    "meme": [
        "{gold} players celebrating like they just won the Stanley Cup at 19. as they should",
    ],
    "stats": [
        "Tournament MVP {mvp}: {mvp_line}.",
    ],
}

EVENT_TWEETS["wjc_opening"] = {
    "headline": [
        "The World Juniors are underway in {venue}! {teams_n} countries chasing gold.",
        "Puck drop at the WJC. Favourites: {fav1} and {fav2}.",
    ],
    "insider": [
        "WJC starts today. Draft-eligible players to watch: {watch}. Every shift is an audition.",
        "Holiday hockey is back. {fav1} come in as favourites, {fav2} close behind.",
    ],
    "meme": [
        "boxing day plans: World Juniors. new year's plans: World Juniors. every plan: World Juniors",
    ],
}

# Games: the feed picks the angle from the box score. {opp} is the other club's
# nickname, {score} "4-2", {rec} the record, {top} the top scorer's last name,
# {line} his line, {gk} the winning/losing goalie's last name, {saves} his saves,
# {shots_for}/{shots_against} this club's shots and the other club's.

EVENT_TWEETS["game_overtime"] = {
    "fan_up": [
        "OVERTIME WINNER. {score}. extra hockey is the best hockey when you win it",
        "free hockey and we won it. {top} you beautiful man",
        "my heart rate during that OT: not medically advisable. {score} W",
        "stole the extra point from the {opp}. {rec} now",
    ],
    "fan_down": [
        "at least we got the loser point. that's all I've got",
        "lost in OT to the {opp}. one point is better than zero I guess",
        "3-on-3 is a coin flip and we lost the flip. {score}",
    ],
}

EVENT_TWEETS["game_shootout"] = {
    "fan_up": [
        "shootout win. ugly, lucky, two points. I'll take it",
        "the skills competition went our way. {rec}",
    ],
    "fan_down": [
        "losing in a shootout should be illegal. one point, whatever",
        "shootouts are a gimmick and we're bad at the gimmick",
    ],
}

EVENT_TWEETS["game_blowout"] = {
    "fan_up": [
        "{score}. the {opp} goalie got pulled and I don't blame him",
        "goal parade tonight. {score}. {top} with {line}",
        "that's the most complete game we've played all year. {score}",
        "we scored {gf} goals. the {opp} didn't know what hit them",
    ],
    "fan_down": [
        "{score}. we got embarrassed. I turned it off in the second",
        "losing {score} to the {opp} is a new low. I need answers",
        "the effort tonight was zero. {score} and it felt worse",
        "nobody showed up tonight. {score}. that's on the coach",
    ],
}

EVENT_TWEETS["game_shutout"] = {
    "fan_up": [
        "SHUTOUT for {gk}! {saves} saves. brick wall",
        "{gk} said no to everything tonight. {saves} saves, zero goals",
        "a {score} shutout against the {opp}. {gk} is in the zone",
    ],
    "fan_down": [
        "shut out by the {opp}. zero goals. the power play is a crime scene",
        "{score}. we couldn't score into an empty net tonight",
    ],
}

EVENT_TWEETS["game_goalie_steal"] = {
    "fan_up": [
        "{gk} stole that game. {saves} saves. give the man a raise",
        "we got outshot {shots_against}-{shots_for} and won. {gk} is the MVP",
        "{saves} saves for {gk}. we didn't deserve that one and I don't care",
    ],
    "fan_down": [
        "outshot them {shots_for}-{shots_against} and lost. their goalie stole it",
        "we dominated and lost {score}. hockey is a cruel sport",
        "{shots_for} shots and we still lost. their goalie was unreal",
    ],
}

EVENT_TWEETS["game_one_goal"] = {
    "fan_up": [
        "one-goal win against the {opp}. tight game, big two points",
        "hung on for dear life in the last five minutes. {score} W",
        "white-knuckle win. {score}. I need a nap",
    ],
    "fan_down": [
        "lost by one. one bounce. {score}",
        "close but not close enough. {score} to the {opp}",
        "a one-goal loss where we didn't deserve more. {score}",
    ],
}

EVENT_TWEETS["game_star_night"] = {
    "fan_up": [
        "{top} tonight: {line}. he's on another level",
        "{top} with {line}. put him on the all-star ballot right now",
        "{line} for {top}. carried us tonight",
    ],
    "fan_down": [
        "{top} had {line} and we still lost. waste of a great night",
    ],
}

EVENT_TWEETS["game_playoff_race"] = {
    "fan_up": [
        "huge two points in the race. {rec} and climbing",
        "every win matters now. {score} over the {opp}. the playoff spot is ours to lose",
    ],
    "fan_down": [
        "can't keep losing games like this in a playoff race. {rec}",
        "{score} loss and the wildcard just got further away",
        "losing to a team we're chasing is the worst kind of loss",
    ],
}

EVENT_TWEETS["game_lottery_team"] = {
    "fan_up": [
        "nice win but it hurts our lottery odds. I'm a complicated person",
        "a win in a lost season. we'll take it, don't tell the draft board",
    ],
    "fan_down": [
        "another loss. at least the lottery odds are improving",
        "{rec}. I've started watching junior hockey instead",
    ],
}

# Injuries. {last}, {team}/{abbr}/{nick}, {games} estimated games, {out} "week-to-week".
EVENT_TWEETS["injury_star"] = {
    "insider": [
        "Big blow for {abbr}: {name} is {out} (about {games} games). He's their best {posword}.",
        "{name} out about {games} games. That changes {abbr}'s season. Watch their call-up and trade moves this week.",
    ],
    "fan_down": [
        "{last} out {games} games. season is over. pack it up",
        "losing {last} for {games} games is the worst news we could get",
        "please be ok {last}. this team is nothing without you",
    ],
    "rival": [
        "{abbr} without {last} for {games} games? that's a different team now",
    ],
    "beat": [
        "{last} was seen leaving the rink in a walking boot. Club says about {games} games.",
        "Next man up for the {nick}: {last} is {out}. The lineup is getting thin at {posword}.",
    ],
}

EVENT_TWEETS["injury_depth"] = {
    "beat": [
        "{name} is {out}. The {nick} will recall a forward from the AHL.",
        "{last} ({out}) joins the injury list. Depth gets tested again.",
    ],
    "fan_down": [
        "another injury. {last} out {games}. our medical staff needs a medical staff",
    ],
}

EVENT_TWEETS["injury_goalie"] = {
    "insider": [
        "{abbr} lose their starter: {name} is {out}. Backup takes the net, and they'll look at the goalie market.",
    ],
    "fan_down": [
        "{last} hurt and our backup is starting. light a candle",
        "starting goalie out {games} games. I've seen this movie and it ends badly",
    ],
    "rival": [
        "{abbr} without {last} in net. circle the next game on the calendar",
    ],
}

# Streaks. {last}, {streak} games, {pts} points, {season_line}.
EVENT_TWEETS["streak_hot"] = {
    "fan_up": [
        "{last} has points in {streak} straight. he's carrying us",
        "{streak}-game point streak for {last}. don't talk to him, don't jinx it",
        "{last} is on fire. {pts} points in {streak} games",
    ],
    "rival": [
        "{last} is on a heater and we play them next. great",
    ],
}

EVENT_TWEETS["streak_cold"] = {
    "fan_down": [
        "{last} pointless in {streak}. at {cap} a year?? wake up",
        "{streak} games without a point for {last}. bench him or play him with better linemates",
        "{last} hasn't touched the scoresheet in {streak}. something is wrong",
    ],
    "beat": [
        "{last} on his slump: 'The chances are there. They'll go in.' {streak} games without a point.",
    ],
}


def _more(angle: str, voice: str, lines: List[str]) -> None:
    EVENT_TWEETS.setdefault(angle, {}).setdefault(voice, []).extend(lines)


# --- More draft lines ------------------------------------------------------
_more("draft_value", "headline", [
    "{name} is headed to {city}. The {nick} take the {league} {posword} at {pick}.",
    "Pick is in: {abbr} select {name} ({nation}), {pickord}.",
    "{abbr} add {name}, a {posword} out of the {league}, at No. {pick}.",
    "{name} hears his name at {pick}. He's a {nick}.",
    "Round {round}, pick {pick}: {name} to {abbr}.",
    "The {nick} go {posword} with No. {pick}: {name}.",
])
_more("draft_value", "insider", [
    "{abbr} have liked {last} since December. He's a {posword} who does a lot of things right.",
    "No drama at {pick}. {abbr} take {last}, a player ranked right around there.",
    "{last} isn't a home-run swing, but {abbr} needed bodies at {posword} and he's a safe one.",
    "{last} has an NHL frame and a good motor. {abbr} will let him cook in the {league} another year.",
    "Two teams before {abbr} were on {last}. They got him at {pick}.",
    "{last}'s skating took a big step this season. That's what {abbr} were betting on.",
    "{abbr} picked a {posword} with a high floor at {pick}. {last} will be a pro.",
    "{last} at {pick} matches the board. {abbr} stayed disciplined.",
])
_more("draft_value", "fan_up", [
    "watched some {last} clips. the hands are real. good pick",
    "{last} is a {posword} and we needed a {posword}. sometimes it's that simple",
    "happy with {last}. smart, quiet, good pick",
    "the scouts earned their money tonight. {last} is a nice get",
    "can't wait to see {last} at development camp",
    "{last} is going to be one of those guys you love in four years",
])
_more("draft_value", "fan_down", [
    "{last}? I had to google him. I'm sure he's great (I'm not sure)",
    "we went safe again. at some point you have to swing",
    "the guy I wanted went two picks earlier. {last} is fine I guess",
])
_more("draft_value", "rival", [
    "{abbr} took {last}. makes sense. moving on",
    "boring pick for {abbr}, and boring picks usually work out. annoying",
])
_more("draft_value", "beat", [
    "{last} will be at the {nick} development camp next week. He told reporters he's 'ready to work.'",
    "The {nick} say {last} reminds their staff of a younger version of a current roster player. They wouldn't say who.",
    "{last} had his whole family in the stands. His grandmother wore a {nick} scarf she bought two hours earlier.",
    "{last} is the {nick}'s {ordinal_pick} pick tonight. They've gone heavy on {posword}s.",
])
_more("draft_value", "stats", [
    "{last}'s draft year: {stock_reason}. Players with that line taken in round {round} usually reach the AHL within two years.",
    "{last} ({league}) was ranked {rank}. Picked {pick}. Basically right on value.",
])

_more("draft_steal", "headline", [
    "{abbr} can't believe their luck: {name} at {pick}. Ranked No. {rank}.",
    "{name}'s slide ends at {pick}. The {nick} grab a top-{rank_cap} talent.",
])
_more("draft_steal", "insider", [
    "Several teams had {last} in their top 10 internally. {abbr} got him at {pick} and didn't have to trade up.",
    "{last} slipping to {pick} says more about the teams ahead of {abbr} than about the player.",
    "{abbr} were ready to trade up for {last}. They didn't have to. He fell into their lap.",
    "Winner of the night so far: {abbr}. {last} at {pick} is great value.",
])
_more("draft_steal", "beat", [
    "{last} admitted the wait was hard. 'I kept looking at my phone,' he said. The {nick} ended it at {pick}.",
    "{abbr} brass high-fived when {last} was still there at {pick}. Caught on the broadcast.",
])
_more("draft_steal", "fan_up", [
    "{last} at {pick} might be the best pick we've made in ten years",
    "ranked {rank}. picked {pick}. I'm going to say it: steal of the draft",
    "the board did us a huge favour tonight. thank you {last}",
    "{last} slides and we pounce. this is the best night of my summer",
])
_more("draft_steal", "stats", [
    "Players ranked in the top {rank_cap} who slid {gap}+ spots: about 6 in 10 still became NHL regulars.",
])

_more("draft_reach", "insider", [
    "Hearing {abbr} had {last} top-15 on their list. Public boards had him {rank}. Somebody's going to be wrong.",
    "{last} at {pick} is what happens when a team trusts its own scouts over consensus.",
    "{abbr} liked {last}'s compete and the {need} fit more than the higher-ranked guys left.",
])
_more("draft_reach", "fan_down", [
    "the board was RIGHT THERE. {last} at {pick} is a reach and everyone knows it",
    "we could have traded back ten spots and still got {last}. I'm so tired",
    "my mock had {last} going in the {round_ord}. we took him at {pick}",
    "{last} might be good, but you don't take a No. {rank} guy at {pick}. that's not how value works",
])
_more("draft_reach", "rival", [
    "{abbr} just made our pick easier by taking {last} that early. thank you",
    "the {abbr} war room is either full of geniuses or nobody checked the board",
])
_more("draft_reach", "beat", [
    "{abbr} GM on the {last} pick: 'In three years nobody will remember where he was ranked.'",
])

_more("draft_top5", "insider", [
    "Top-five picks don't always play right away. {last} might. He's {league} strong already.",
    "{abbr} didn't take calls on {pick}. They had {last} in their top three all season.",
    "{last} had the best combine numbers of anyone in this range. {abbr} noticed.",
])
_more("draft_top5", "fan_up", [
    "a top-five pick in our colours. {last} is going to change things",
    "{last} at {pick}. this franchise is finally building something",
    "the rebuild has a face now. {last} welcome home",
])

_more("draft_goalie", "insider", [
    "Goalies drafted in this range are a five-year bet. {abbr} have the patience. {last} is the bet.",
    "{last} is calm, big, and tracks pucks well. {abbr} think he's a starter by 24.",
])
_more("draft_goalie", "fan_up", [
    "{last} could be our goalie for a decade. patience everyone",
])
_more("draft_euro", "insider", [
    "{last} will likely play another season in the {league}. {abbr} like that he's facing men every night.",
    "{nation} produced another first-round talent. {abbr} jump on {last}.",
])
_more("draft_euro", "fan_up", [
    "European prospects are always underrated. {last} is going to surprise people",
])
_more("draft_risk", "insider", [
    "{last} admitted mistakes in interviews, per sources. Some teams liked the honesty. {abbr} did.",
    "This is the boom-or-bust pick of the draft. {last} has top-10 tools.",
])
_more("draft_risk", "fan_down", [
    "talent isn't everything. I hope {abbr} know what they're doing with {last}",
])
_more("draft_late_steal", "fan_up", [
    "{last} in the {round_ord}. our scouts deserve a raise",
    "day two and we still find first-round talent. {last} let's go",
])
_more("draft_late_steal", "beat", [
    "{abbr} didn't expect {last} to be there in the {round_ord}. Their head scout called it a 'gift.'",
])
_more("draft_trade_up", "insider", [
    "{climber} moving up for their guy. They paid {paid} and now pick at {to_pick}.",
    "That's the price to climb {moved} spots this year: {paid}.",
])
_more("draft_trade_up", "meme", [
    "{climber} GM sprinting to the {dropper} table with a napkin offer",
    "{dropper} GM after collecting {paid} to move down {moved} spots: 'business is business'",
])
_more("draft_user_pick", "beat", [
    "{last} said he grew up watching the {nick}. 'This is surreal,' he said.",
    "Asked what he brings, {last} said 'work ethic and a shot.' The {nick} scouts nodded.",
    "{last} will go back to the {league} next season. The plan is development, not a rushed debut.",
])

# --- More free agency ------------------------------------------------------
_more("fa_star", "headline", [
    "{name} picks {city}. {years} years, {total}. The market's biggest name is a {nick}.",
    "Breaking: {name} signs a {years}-year deal with {abbr} worth {aav} a season.",
])
_more("fa_star", "insider", [
    "{abbr} won the {last} sweepstakes. Several teams offered more years. {abbr} offered the role.",
    "{last}'s camp narrowed it to three teams on the first day. {abbr} closed it.",
    "Ownership approved the {last} offer weeks ago. {abbr} had cap space set aside for this.",
])
_more("fa_star", "fan_up", [
    "the biggest free agent in the market chose US. {last} I love you",
    "{last} in {city} for {years} years. I'm calling in sick tomorrow",
    "this is the day the franchise turned. {last} signed",
])
_more("fa_star", "rival", [
    "{last} signing with {abbr} just made the division so much harder",
    "our GM was 'in on {last}' apparently. sure he was",
])
_more("fa_bargain", "insider", [
    "{abbr} keep finding value. {last} at {aav} will look good on their cap sheet.",
    "{last} could've gotten more elsewhere. Wanted the fit and the coach in {city}.",
])
_more("fa_bargain", "fan_up", [
    "{last} at {aav}. our GM is quietly having a great summer",
    "a {ovr} OVR player for {aav}. that's how you win with a cap",
])
_more("fa_overpay", "insider", [
    "Market check: {last} at {aav} will push other asks up. Agents were texting each other within minutes.",
    "{abbr} had to pay a premium to get {last}. Teams with cap room this summer have the leverage.",
])
_more("fa_overpay", "fan_down", [
    "{aav}... for {last}... I'm going to need someone to explain the plan",
    "remember when we had cap space. that was nice. RIP after the {last} deal",
    "{last} is a good player. {aav} good? no",
])
_more("fa_overpay", "rival", [
    "{abbr} overpaid {last} and now they're stuck. our GM would never (our GM would absolutely)",
])
_more("fa_depth", "insider", [
    "{abbr} add {last} on a cheap deal. Can play up and down the lineup.",
    "{last} brings experience and penalty killing. {aav} is fair.",
])
_more("fa_depth", "fan_up", [
    "{last} for {aav} is a smart depth move. not flashy but needed",
    "depth wins in the playoffs. {last} helps",
])
_more("fa_depth", "fan_down", [
    "{last} is fine but where's the real move",
    "another depth guy. we needed a top-six piece",
])
_more("fa_goalie", "insider", [
    "The goalie market moved with {last}. Teams waiting on cheaper options now have fewer of them.",
])
_more("fa_goalie", "fan_up", [
    "a real starter in net. {last} I'm already in love",
])
_more("fa_contender_add", "insider", [
    "{abbr} are going for it this season. {last} fills the last real hole in the lineup.",
])
_more("fa_contender_add", "fan_up", [
    "we're all in and I'm here for it. {last} is a great add",
])
_more("fa_rebuild_vet", "insider", [
    "{last} gets a big role in {city} this year. If he plays well, contenders will call in February.",
])
_more("fa_prove_it", "insider", [
    "{last} chose one year in {city} to rebuild his value. Smart bet if he plays big minutes.",
])
_more("fa_prove_it", "fan_up", [
    "low-risk signing. if {last} bounces back this is a steal",
])
_more("fa_vet_term", "insider", [
    "{abbr} paying for {last}'s past and present. The future part is the risk.",
])
_more("fa_user_signing", "beat", [
    "The {nick} GM on {last}: 'He brings exactly what our room needs.'",
    "{last}'s first words as a {nick}: 'I want to be part of something here.'",
])

# --- More trades / deadline -----------------------------------------------
_more("trade_rental", "insider", [
    "{buyer} were in on several rentals. {last} was the one that fit their cap and their need at {posword}.",
    "{seller} turned an expiring contract into {got}. Clean sell.",
    "{last} brings playoff experience. {buyer} needed that more than anything.",
    "Expect {buyer} to be done after this. {last} was the priority.",
])
_more("trade_rental", "fan_up", [
    "{last} is the kind of player who wins you a playoff round. great add",
    "the GM is going for it this year and I am fully on board. {last} welcome",
    "{last} for a few months and a real shot at a long run. worth it",
])
_more("trade_rental", "seller_up", [
    "{last} was gone in July either way. getting {got} for him is a win",
    "smart sell. thank you {last}, go win something",
])
_more("trade_rental", "seller_down", [
    "we really couldn't get more for {last} than {got}? weak",
])
_more("trade_rental", "rival", [
    "{buyer} getting {last} for {got} is daylight robbery. why didn't we do that",
])
_more("trade_haul", "insider", [
    "{seller} didn't blink. {buyer} met the price for {last}: {got}.",
    "{buyer} have now traded a first-rounder for the second straight year. All in.",
    "{last} had term left, which is why the price was so high. {buyer} get him for more than a rental.",
])
_more("trade_haul", "seller_up", [
    "{got}. that's a franchise-altering return. {last} we'll miss you",
    "the GM got a great deal for {last}. rebuild accelerated",
])
_more("trade_haul", "fan_down", [
    "we're mortgaging the future for {last}. hope he's worth it",
])
_more("trade_blockbuster", "insider", [
    "{last} to {buyer} is the biggest trade of the year so far. The price: {got}.",
    "A lot of teams called {seller} about {last}. {buyer} were the only ones willing to pay the full price.",
    "{buyer} now have one of the best top-sixes in the league with {last} added.",
])
_more("trade_blockbuster", "fan_up", [
    "{last_upper} IS COMING HERE. I'm screaming",
    "the GM swung big. {last} changes everything. cup window is OPEN",
])
_more("trade_blockbuster", "seller_down", [
    "I bought a {last} jersey last month. great timing",
    "how do you trade {last}. I'll never understand this front office",
])
_more("trade_blockbuster", "rival", [
    "{buyer} just won the trade deadline and it's not close",
    "{last} to {buyer}. the playoff picture just shifted",
])
_more("trade_hockey", "insider", [
    "Both teams wanted change. {buyer} get {last}, a {posword}; {seller} get {got}.",
    "Lateral move on paper, but {buyer} think {last} fits their system better.",
])
_more("trade_hockey", "fan_up", [
    "{last} plays the exact style our coach wants. good trade",
    "not a blockbuster but {last} helps. I like it",
])
_more("trade_hockey", "seller_up", [
    "{got} fits better here. good hockey trade",
])
_more("trade_hockey", "rival", [
    "a hockey trade in this economy? both teams look fine",
])
_more("trade_cap", "insider", [
    "{seller} had to make room. {last} and his {cap} cap hit go to {buyer}.",
    "{buyer} have space and used it. They get a sweetener for taking {last}'s contract.",
])
_more("trade_cap", "seller_up", [
    "finally got out from under that contract. {last} to {buyer}, good luck",
])
_more("trade_cap", "rival", [
    "{buyer} are the league's cap dumping ground now. they get paid to take contracts",
])
_more("trade_user_buy", "beat", [
    "{last} will join the {buyer_nick} on the road. The coach plans to use him on the power play right away.",
])
_more("trade_user_sell", "beat", [
    "{last}'s locker was cleared within the hour. The {seller_nick} turn the page.",
])
_more("deadline_trade", "insider", [
    "With {days_left} day(s) left, the market is moving. {last} to {buyer} sets a price for similar players.",
    "Contenders are reacting to {buyer} adding {last}. Expect a domino or two.",
])
_more("deadline_trade", "rival", [
    "{buyer} getting better at the deadline while we stand still. classic",
])
_more("deadline_countdown_week", "insider", [
    "Rental prices look high this year. Sellers want a first for anything decent.",
    "Contenders tell me they're 'shopping at the top of the market.' Big names could move.",
])
_more("deadline_countdown_week", "fan_up", [
    "one week. please add a {need_word}. that's all I want",
])
_more("deadline_countdown_week", "fan_down", [
    "sell. sell everything. we need picks",
])
_more("deadline_countdown_eve", "insider", [
    "Several teams have asked about {hot_name}. {hot_team} haven't budged on their price.",
    "Tonight is when agents call clients to tell them to keep their phone on. Big day tomorrow.",
])
_more("deadline_countdown_eve", "meme", [
    "every insider tonight: 'something is brewing'. every fan: refreshes 400 times",
])
_more("deadline_day_open", "insider", [
    "Deadline day. Calls are flying. {hot_name} is still the name everybody's asking about.",
    "Morning check-in: {top_buyer} are the most aggressive buyer. {top_seller} the most active seller.",
])
_more("deadline_day_open", "meme", [
    "my boss today: 'you seem distracted.' me: refreshing the trade tracker under my desk",
])
_more("deadline_day_close", "insider", [
    "That's it for the deadline. {trades_n} trades in the final week, {players_n} players moved.",
    "The buyers paid the price this year. {busiest} were the busiest. {top_moved} the biggest name.",
])
_more("deadline_day_close", "fan_down", [
    "no moves. the GM looked at our roster and said 'good enough.' it's not",
])
_more("deadline_day_close", "fan_up", [
    "good deadline. we got better and kept the future. that's how you do it",
])

# --- More World Juniors -----------------------------------------------------
_more("wjc_result", "headline", [
    "{winner} pick up the win over {loser}, {score}, in {round_name} action.",
    "{winner} {wg}-{lg} {loser}. Another day, another WJC result.",
])
_more("wjc_result", "insider", [
    "{winner} played a mature game against {loser}. Their D-corps moved the puck well under pressure.",
    "{loser} were in it until the third. {winner} had more depth.",
    "Good test for {winner}: {loser} pushed them. That's the kind of game you want before the knockout round.",
])
_more("wjc_result", "fan_up", [
    "another W for {winner}. {score}. this group is special",
    "{winner} handled business. {score}",
])
_more("wjc_result", "rival", [
    "{loser} need a better effort. {score} won't get it done in the playoffs",
])
_more("wjc_blowout", "insider", [
    "{winner} were too fast for {loser}. Tournament hockey has big gaps between the top and bottom teams.",
])
_more("wjc_blowout", "fan_up", [
    "{winner} scored {wg}. this is the most fun I've had watching hockey all year",
])
_more("wjc_upset", "insider", [
    "{loser} will need to regroup fast. An upset like this changes the group standings.",
    "{winner} played the perfect road game. Blocked shots, simple exits, and a goalie on his game.",
])
_more("wjc_upset", "fan_up", [
    "{winner} beat {loser} and I'm going to remember this day forever",
])
_more("wjc_upset", "rival", [
    "{loser} fans were already booking flights to the medal round. oops",
])
_more("wjc_star", "insider", [
    "{star} is the story of the day: {star_line} against {loser}.",
    "Scouts were buzzing about {star} after {star_line}. His draft stock is moving.",
])
_more("wjc_star", "fan_up", [
    "{star_last} is the best player in this tournament. not close",
])
_more("wjc_star_rights", "insider", [
    "{star_rights} have to be happy. {star} with {star_line} on the big stage.",
])
_more("wjc_star_rights", "fan_up", [
    "{star_last} is making our draft look genius. {star_line}",
])
_more("wjc_user_prospect", "beat", [
    "{up_name} ({up_country}) continues a strong tournament: {up_line}. {user_nick} staff are in the building.",
])
_more("wjc_user_prospect", "fan_up", [
    "{up_last} is going to be in our lineup sooner than people think. {up_line}",
])
_more("wjc_elimination", "insider", [
    "{loser}'s tournament ends in the {round_name}. They'll be asking questions back home.",
])
_more("wjc_elimination", "fan_up", [
    "{winner} advance! {score}. one step closer",
])
_more("wjc_gold", "insider", [
    "{gold} were the best-coached team in the tournament. They deserved it.",
    "Tournament awards will be a {gold} party. {mvp} the clear MVP.",
])
_more("wjc_gold", "fan_up", [
    "{gold} WIN GOLD!!! I'm crying at 4 a.m.",
])
_more("wjc_gold", "rival", [
    "{silver} were a goal away. silver hurts",
])
_more("wjc_opening", "insider", [
    "Day one at the WJC. Keep an eye on {watch}. Big tournaments make draft stock.",
])

# --- More games ---------------------------------------------------------------
_more("game_overtime", "fan_up", [
    "overtime hero {top}. {score}. the building went crazy",
    "two points in extra time against the {opp}. we needed that",
])
_more("game_overtime", "fan_down", [
    "lost in overtime. the point helps, the missing point hurts",
])
_more("game_blowout", "fan_up", [
    "the {opp} came into our building and got run out of it. {score}",
    "{score}. send the tape to every team in the league",
])
_more("game_blowout", "fan_down", [
    "the defence went missing tonight. {score} to the {opp}. brutal",
    "lost {score}. I want to see changes before the next game",
])
_more("game_shutout", "fan_up", [
    "{gk} with the shutout. {saves} saves. the {opp} never had a chance",
])
_more("game_shutout", "fan_down", [
    "zero goals against the {opp}. the offence needs a search party",
])
_more("game_goalie_steal", "fan_up", [
    "{gk} carried us tonight. {saves} saves",
    "we got outshot badly and still won because {gk} is that good",
])
_more("game_goalie_steal", "fan_down", [
    "we outplayed them and lost. their goalie stole it. that's hockey",
])
_more("game_one_goal", "fan_up", [
    "{score}. not pretty, but two points are two points",
    "won by one against the {opp}. the defence held",
])
_more("game_one_goal", "fan_down", [
    "{score}. a goal short again. we keep losing these",
])
_more("game_star_night", "fan_up", [
    "{top} is playing the best hockey of his career. {line} tonight",
    "{top}: {line}. what a player",
])
_more("game_playoff_race", "fan_up", [
    "we're making a push. {rec}. playoff hockey is coming",
])
_more("game_playoff_race", "fan_down", [
    "{rec}. we're running out of games to make this up",
])
_more("injury_star", "fan_down", [
    "{last} out {games} games. worst possible time",
    "watching {last} leave the ice was the scariest moment of the season",
])
_more("injury_star", "insider", [
    "{abbr} will look at the trade market after the {last} injury. They have the cap room to add.",
])
_more("streak_hot", "fan_up", [
    "{last} {streak} straight with a point. somebody give him a raise",
])
_more("streak_cold", "fan_down", [
    "{last} has gone cold at the worst time. {streak} games, no points",
])

# --- Headlines (media outlets) and extra voices -------------------------------
_more("draft_steal", "headline", [
    "Value pick of the night? {abbr} land {name} at {pick}.",
    "{name} drops to {pick}. {abbr} don't hesitate.",
    "The fall is over: {name} goes to the {nick}.",
])
_more("draft_reach", "headline", [
    "{abbr} trust their list: {name} at {pick} (ranked {rank}).",
    "Off the board at {pick}: {abbr} take {name}.",
])
_more("draft_goalie", "headline", [
    "Between the pipes: {abbr} draft {name} at {pick}.",
])
_more("draft_defence", "headline", [
    "Blue-line add: {abbr} take {name}, {league}, at {pick}.",
    "{abbr} go defence at {pick}: {name}.",
])
_more("draft_defence", "insider", [
    "{last} logs big minutes in the {league} and kills penalties. {abbr} love that profile.",
    "{last} is a mobile {posword}. {abbr} see a second-pair guy with upside.",
])
_more("draft_defence", "fan_up", [
    "big mobile D. exactly what we needed. {last} welcome",
])
_more("draft_euro", "beat", [
    "{last} will stay in {nation} next season. The {nick} European scout has watched him since he was 15.",
])
_more("draft_chl", "headline", [
    "{league} standout {name} goes {pickord} to {abbr}.",
])
_more("draft_chl", "fan_up", [
    "{league} production translates. {last} is going to be fun",
])
_more("draft_college", "headline", [
    "College-bound {name} drafted by {abbr} at {pick}.",
])
_more("draft_risk", "beat", [
    "{abbr} GM on {last}: 'We did our homework. We believe in the kid.'",
])
_more("draft_traded_pick", "headline", [
    "{abbr} turn the {via} pick into {name}.",
])
_more("draft_traded_pick", "insider", [
    "Good use of the {via} pick by {abbr}. {last} was the best player left on many boards.",
])
_more("draft_round1_recap", "headline", [
    "Night one done: {trades_n} trades, a {steal_name} slide and a {reach_name} surprise.",
])
_more("draft_round1_recap", "insider", [
    "Round 1 grades, quick version: {steal_abbr} the winner with {steal_name}. {reach_abbr} the boldest with {reach_name}.",
])

_more("fa_bargain", "headline", [
    "{abbr} find value: {name}, {term}, {aav}.",
    "Under-the-radar signing: {name} to {abbr} for {aav}.",
])
_more("fa_overpay", "headline", [
    "Big money for {name}: {abbr} commit {total}.",
    "{name} gets paid: {years} years, {aav} AAV with the {nick}.",
])
_more("fa_depth", "beat", [
    "{last} adds depth for the {nick}. Expect him on the fourth line and second PK unit.",
])
_more("fa_goalie", "beat", [
    "{last} gives the {nick} a real 1A/1B in net. The coach called him a 'calm presence.'",
])
_more("fa_contender_add", "headline", [
    "Contender adds: {abbr} sign {name}, {years}x{aav}.",
])
_more("fa_rebuild_vet", "headline", [
    "{abbr} add veteran {name} on a {term} deal.",
])
_more("fa_vet_term", "headline", [
    "{name}, {age}, signs a {years}-year deal with the {nick}.",
])
_more("fa_prove_it", "fan_down", [
    "one year for {last}. we'll be doing this again next summer",
])
_more("fa_day1", "headline", [
    "Free agency opens with a bang: {count} signings, {top_name} leads the way.",
])
_more("fa_day1", "insider", [
    "{busiest} were the busiest team on day one. Money flowed early.",
])

_more("trade_rental", "headline", [
    "{buyer} load up: {name} acquired from {seller}.",
    "Expiring {posword} {name} traded to {buyer}.",
])
_more("trade_haul", "headline", [
    "{seller} cash in on {name}: {got} from {buyer}.",
])
_more("trade_blockbuster", "headline", [
    "Franchise-altering trade: {name} goes to {buyer}.",
])
_more("trade_hockey", "headline", [
    "{buyer}, {seller} complete a player swap headlined by {name}.",
])
_more("trade_cap", "headline", [
    "Cap relief for {seller}: {name} dealt to {buyer}.",
])
_more("trade_retained", "headline", [
    "{seller} retain {retain} as {name} heads to {buyer}.",
])
_more("trade_picks", "insider", [
    "Small move between {buyer} and {seller}. Draft capital shuffle, nothing more.",
])
_more("deadline_trade", "headline", [
    "Deadline week: {buyer} acquire {name} with {days_left} day(s) to go.",
])

_more("wjc_overtime", "headline", [
    "Extra time needed: {winner} beat {loser} {score} in overtime.",
])
_more("wjc_overtime", "insider", [
    "Tournament overtime is the best hockey there is. {winner} survive {loser}.",
])
_more("wjc_shutout", "fan_up", [
    "our goalie was unbeatable. {score} shutout",
])
_more("wjc_shutout", "rival", [
    "{loser} couldn't score on {winner}'s goalie. not even once",
])
_more("wjc_star", "headline", [
    "Player of the game: {star} ({star_country}), {star_line}.",
])
_more("wjc_user_prospect", "insider", [
    "Strong outing for {user_nick} prospect {up_name}: {up_line}. Scouts noticed.",
])
_more("wjc_elimination", "headline", [
    "{winner} eliminate {loser}, {score}.",
])
_more("wjc_gold", "beat", [
    "{mvp} ({mvp_country}) named tournament MVP: {mvp_line}.",
])

# Game recaps written by the beat writer (one line, all facts from the box score).
EVENT_TWEETS["game_recap_win"] = {
    "beat": [
        "{abbr} beat the {opp} {score}. {top}: {line}. They're {rec}.",
        "{score} win over the {opp}. {top} led the way with {line}. {abbr} now {rec}.",
        "{abbr} take care of the {opp}, {score}. {gk} with {saves} saves.",
        "A {score} win for {abbr}. Shots {shots_for}-{shots_against}. {top} had {line}.",
        "{abbr} improve to {rec} with a {score} result against the {opp}.",
    ],
}
EVENT_TWEETS["game_recap_loss"] = {
    "beat": [
        "{abbr} fall {score} to the {opp}. Record: {rec}.",
        "{score} loss to the {opp}. {abbr} outshot them {shots_for}-{shots_against} and couldn't finish.",
        "{abbr} drop a {score} decision. {top} had {line} in a losing effort.",
        "Rough night: {abbr} lose {score} to the {opp}. They're {rec}.",
    ],
}

_more("injury_star", "headline", [
    "{abbr} lose {name} for about {games} games.",
    "Injury update: {name} ({abbr}) is {out}.",
])
_more("injury_depth", "headline", [
    "{abbr}: {name} {out}.",
])
_more("injury_goalie", "headline", [
    "{abbr} starting goalie {name} out about {games} games.",
])
_more("injury_goalie", "beat", [
    "The {nick} will ride the backup for about {games} games while {last} recovers.",
])
_more("streak_hot", "stats", [
    "{last}: points in {streak} straight, {pts} points in that span. Season: {season_line}.",
])
_more("streak_cold", "stats", [
    "{last} has gone {streak} games without a point. Season: {season_line}.",
])

# --- Extra fan voices for the busiest angles ----------------------------------
_more("draft_value", "fan_up", [
    "{last} looks like a {nick} already. good pick",
    "I'll be watching every {league} game {last} plays this year",
    "{posword} depth was a problem. {last} helps fix it",
    "{last} has a great shot. pp1 in three years, calling it",
    "this draft is going well for us. {last} is a nice add",
    "{last}'s highlight package goes hard. I'm sold",
])
_more("draft_value", "fan_down", [
    "{last} is a fine pick but nobody is buying jerseys for this one",
    "I wanted a forward, we took a {posword}. ok",
    "{last} at {pick}. sure. I'll trust the scouts. again",
])
_more("draft_value", "rival", [
    "{abbr} draft well every year and it's starting to annoy me",
    "{last} to {abbr}. good player. I won't think about it again until he scores against us",
])
_more("draft_steal", "fan_up", [
    "{last} at {pick} is going to be a highlight on every draft-steal list in five years",
    "I'm framing the {last} pick. ranked {rank}, taken {pick}",
])
_more("draft_steal", "rival", [
    "{last} to {abbr} at {pick}. our scouts are fired. all of them",
])
_more("draft_reach", "fan_up", [
    "everyone calling it a reach will be quiet when {last} is a top-six {posword}",
    "I trust our scouts more than a website's ranking. welcome {last}",
])
_more("draft_reach", "fan_down", [
    "the same front office that loves reaching. {last} at {pick}. I'm tired",
])
_more("draft_top5", "fan_down", [
    "{last} is good but the guy who went one pick later is better. I'll say it",
])
_more("draft_goalie", "fan_down", [
    "a goalie with our first pick. I'll be 40 when he's ready",
])
_more("draft_late_steal", "fan_up", [
    "first-round talent in the {round_ord}. our draft just got way better",
])

_more("fa_star", "fan_up", [
    "{last} chose us over every contender in the league. respect",
    "the jersey line for {last} is going to be around the block",
])
_more("fa_star", "fan_down", [
    "{total} is a lot. I love {last} but that's a lot",
])
_more("fa_bargain", "fan_up", [
    "{last} at {aav}. our cap guy deserves a statue",
    "great player, great price. {last} welcome",
])
_more("fa_overpay", "fan_up", [
    "overpay or not, {last} makes us better. it's just money",
])
_more("fa_overpay", "fan_down", [
    "we're going to regret this {last} contract by year two",
    "the GM got fleeced by an agent again. {aav} for {last}",
])
_more("fa_depth", "fan_up", [
    "{last} is a glue guy. every winning team has a few",
])
_more("fa_goalie", "fan_down", [
    "a goalie on a {years}-year deal. pray for us",
])
_more("fa_contender_add", "fan_up", [
    "{last} has playoff experience. that's exactly what we were missing",
])
_more("fa_rebuild_vet", "fan_up", [
    "veteran leadership for the kids. smart signing",
])

_more("trade_rental", "fan_up", [
    "{last} is exactly the {posword} we needed for the playoffs",
    "a rental who can actually play. great deadline move",
])
_more("trade_rental", "fan_down", [
    "another rental. we keep paying picks for a few months of players",
])
_more("trade_rental", "seller_up", [
    "{got} for {last}. GM read the market right",
])
_more("trade_haul", "fan_up", [
    "{last} is worth every pick. go win",
])
_more("trade_haul", "seller_down", [
    "they traded our best {posword} for picks. I'm going to need a year off",
])
_more("trade_blockbuster", "fan_down", [
    "{last} is a star but the price was steep. {got}",
])
_more("trade_blockbuster", "seller_up", [
    "it hurts but {got} is a massive return for {last}",
])
_more("trade_hockey", "fan_down", [
    "I liked the guy we gave up more than {last}. we'll see",
])
_more("trade_hockey", "seller_down", [
    "{last} was a fan favourite here. tough day",
])
_more("trade_cap", "fan_down", [
    "we're taking on {last}'s {cap}? that money had better come with a good pick",
])
_more("trade_cap", "seller_down", [
    "paying assets to dump a contract we signed two years ago. the cycle of pain",
])

_more("wjc_result", "fan_up", [
    "{winner} are rolling. {score}. gold or bust",
    "great team effort from {winner}. {score}",
])
_more("wjc_result", "rival", [
    "{loser} look lost out there. {score}",
])
_more("wjc_blowout", "rival", [
    "{loser} will want to forget this one fast. {score}",
])
_more("wjc_upset", "rival", [
    "{loser} lost to {winner}? that's the best thing I've seen all tournament",
])
_more("wjc_star", "fan_up", [
    "{star_last} is a superstar in the making. {star_line}",
])
_more("wjc_elimination", "rival", [
    "{loser} out early. the knives will be out back home",
])
_more("wjc_gold", "fan_up", [
    "GOLDEN. {gold} on top of the world. what a tournament",
])

_more("game_overtime", "fan_up", [
    "OT win. {score}. I aged five years in that overtime",
])
_more("game_overtime", "fan_down", [
    "OT loss. the point is nice but we let two slip away",
])
_more("game_shootout", "fan_up", [
    "shootout W. the shooters showed up when it counted",
])
_more("game_shootout", "fan_down", [
    "shootout loss. one point. moving on",
])
_more("game_blowout", "fan_up", [
    "{score}. the {opp} goalie has seen enough of us for a while",
])
_more("game_blowout", "fan_down", [
    "{score}. I'm not even mad, just disappointed",
])
_more("game_shutout", "fan_up", [
    "{gk} is a wall. {saves} saves, shutout. big game",
])
_more("game_shutout", "fan_down", [
    "no goals. we needed one bounce and never got it",
])
_more("game_goalie_steal", "fan_up", [
    "{gk} stopped {saves}. sometimes your goalie just wins you one",
])
_more("game_goalie_steal", "fan_down", [
    "{shots_for} shots, one bad bounce, and a hot goalie. we lost {score}",
])
_more("game_one_goal", "fan_up", [
    "a one-goal win where the defence came through. {score}",
])
_more("game_one_goal", "fan_down", [
    "so close. {score}. the last five minutes were rough",
])
_more("game_star_night", "fan_up", [
    "{top} with {line}. the best player on the ice by a mile",
])
_more("game_playoff_race", "fan_up", [
    "two points in a race game. {score}. we're in this",
])
_more("game_playoff_race", "fan_down", [
    "lost a race game. {rec}. the margin for error is gone",
])
_more("game_lottery_team", "fan_up", [
    "a win! in this season! I almost forgot what it felt like",
])
_more("game_lottery_team", "fan_down", [
    "{rec}. bring on the draft",
])
_more("injury_star", "fan_down", [
    "{last} hurt. I need to lie down",
    "{games} games without {last}. somebody has to step up",
])
_more("injury_depth", "fan_down", [
    "{last} out {games}. the injury list is longer than the lineup",
])
_more("injury_goalie", "fan_down", [
    "no {last} for {games} games. the backup better be ready",
])
_more("streak_hot", "fan_up", [
    "{last} is having the best stretch of his career. {streak} straight with a point",
])
_more("streak_cold", "fan_down", [
    "{last} {streak} games without a point. send him to the AHL for a weekend",
])

# IceHole thread titles for the big events (same slots as the tweets).
EVENT_THREADS: Dict[str, List[str]] = {
    "draft_first_overall": [
        "[Draft] {name} goes first overall to the {team}",
        "{abbr} select {name} with the 1st pick: discussion thread",
        "The {name} era begins in {city}",
    ],
    "draft_steal": [
        "{name} (ranked {rank}) falls to {abbr} at {pick}. How did this happen?",
        "Steal of the draft? {abbr} get {name} at {pick}",
        "Which teams passed on {name}, and why?",
    ],
    "draft_reach": [
        "{abbr} take {name} at {pick} (ranked {rank}). Reach or smart?",
        "Defend the {name} pick, {fan} fans",
        "Biggest reach of round {round}: {name} to {abbr}?",
    ],
    "draft_risk": [
        "{abbr} gamble on {name}: talent vs character concerns",
        "Was {name} worth the risk at {pick}?",
    ],
    "draft_trade_up": [
        "{climber} trade up to {to_pick}, {dropper} collect {paid}",
        "Who won the {climber}/{dropper} draft-floor trade?",
    ],
    "draft_round1_recap": [
        "Round 1 recap: winners, losers and the {steal_name} slide",
        "Grade every first-round pick (be honest)",
        "Round 1 is done. Best and worst picks?",
    ],
    "fa_star": [
        "[FA] {name} signs with {abbr}: {years}x{aav}",
        "{name} to {city}. Does this make {abbr} a contender?",
        "Grading the {name} contract",
    ],
    "fa_overpay": [
        "Did {abbr} overpay for {name} at {aav}?",
        "{name}'s contract: worst of the summer so far?",
    ],
    "fa_bargain": [
        "{abbr} got {name} for {aav}. Best value signing of the summer?",
    ],
    "fa_day1": [
        "Free Agency Day 1 megathread: {count} signings",
        "Who won day one of free agency?",
    ],
    "trade_blockbuster": [
        "[Trade] {name} traded to {buyer}",
        "{seller} trade {name}. Who won?",
        "Biggest trade of the season: {name} to {buyer}",
    ],
    "trade_haul": [
        "{seller} get {got} for {name}. Fair price?",
        "{buyer} go all in with {name}",
    ],
    "trade_rental": [
        "{buyer} add {name} as a rental. Enough to go deep?",
        "Rental market check: {name} cost {got}",
    ],
    "deadline_countdown_week": [
        "Trade deadline: one week out. Who's buying, who's selling?",
        "Deadline week predictions thread",
    ],
    "deadline_day_open": [
        "TRADE DEADLINE DAY megathread",
        "Deadline day: post your wildest prediction",
    ],
    "deadline_day_close": [
        "Deadline recap: {trades_n} trades this week. Winners and losers?",
        "Grading every team's trade deadline",
    ],
    "wjc_upset": [
        "UPSET: {winner} beat {loser} {score} at the World Juniors",
        "{loser} lose to {winner}. What went wrong?",
    ],
    "wjc_gold": [
        "{gold} win World Junior gold!",
        "WJC final thoughts: {gold} gold, {silver} silver, {bronze} bronze",
        "Tournament MVP {mvp}: where will he be in five years?",
    ],
    "wjc_opening": [
        "World Juniors {venue}: tournament megathread",
        "WJC predictions: who takes gold?",
    ],
    "wjc_star": [
        "{star} ({star_country}) with {star_line}. Is he the best player in the tournament?",
    ],
    "injury_star": [
        "{name} out ~{games} games. How do {abbr} survive this?",
        "{abbr} without {name}: season over or next man up?",
    ],
    "game_goalie_steal": [
        "{gk} stole one tonight: {saves} saves",
    ],
}


EVENT_TWEETS["deadline_day_close_quiet"] = {
    "headline": [
        "The trade deadline has passed without a single trade this week.",
        "Deadline over. A quiet week: sellers held their price and buyers walked away.",
    ],
    "insider": [
        "No deals at the buzzer. Asking prices were too high and the contenders didn't blink.",
        "Quietest deadline in years. Expect the summer trade market to be busy instead.",
        "Teams talked all week and nothing got done. The gap between buyers and sellers never closed.",
    ],
    "fan_up": [
        "no trades means we kept our picks and our prospects. I'm fine with that",
    ],
    "fan_down": [
        "the whole league did nothing at the deadline and somehow our GM did even less",
        "a deadline with zero trades. we waited all week for this?",
    ],
    "meme": [
        "trade deadline day: 30 GMs on the phone for 8 hours, 0 trades. productivity",
        "insiders today: 'nothing yet.' insiders at 3 p.m.: 'nothing.'",
    ],
    "stats": [
        "Deadline week: no trades. The first quiet deadline in this league's recent history.",
    ],
}


EVENT_TWEETS["wjc_medal_game"] = {
    "headline": [
        "WJC {round_name}: {winner} {wg}, {loser} {lg}.",
        "Final score in the {round_name}: {winner} {score} over {loser}.",
        "{winner} win the {round_name}, {score} over {loser}.",
    ],
}


_more("trade_cap", "fan_up", [
    "we have the cap space, so why not get paid to use it. good deal",
    "{last} is a useful player AND we got an asset for taking him. win-win",
    "taking on {cap} for a sweetener. smart use of cap room",
    "{last} fills a spot in the lineup and came with a bonus. I like it",
])
_more("trade_cap", "seller_up", [
    "cap room is an asset too. now spend it wisely",
    "clearing {last}'s deal gives us room to re-sign the core. good move",
])

EVENT_TWEETS["trade_depth"] = {
    "headline": [
        "Depth move: {buyer} acquire {name} from {seller}.",
        "{buyer} add {name} ({posword}) in a minor deal with {seller}.",
    ],
    "insider": [
        "Small move. {buyer} add {last} for depth; {seller} get {got}.",
        "{last} gives {buyer} a bottom-of-the-lineup option. Low-cost depth trade.",
        "{seller} move {last} for {got}. A roster spot opens up for a younger player.",
    ],
    "fan_up": [
        "{last} is a nice depth add. every team needs those",
        "low-key good trade. {last} plays a role we needed",
    ],
    "fan_down": [
        "{last}? ok. not exactly the move I was hoping for",
    ],
    "seller_up": [
        "got {got} for a depth guy. fine by me",
        "{last} was buried on the depth chart. good for him, good for us",
    ],
    "seller_down": [
        "I liked {last}. he worked hard every shift",
    ],
    "rival": [
        "a depth trade. I'll allow it",
    ],
}

EVENT_TWEETS["deadline_trade_minor"] = {
    "insider": [
        "{days_left} day(s) to the deadline: {buyer} add {last}. Smaller move; the bigger names are still out there.",
        "Deadline week keeps moving. {last} to {buyer}, {seller} get {got}.",
        "Another deal with {days_left} day(s) left: {last} to {buyer}.",
    ],
    "meme": [
        "every fanbase refreshing the insider's timeline like it's a stock ticker",
        "deadline week depth trades are the appetizers. where's the main course",
    ],
}
