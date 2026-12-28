"""Numbers for everything a player, a goalie or an official can be seen doing. ``pixelMoves.js`` paints the same numbers:
40-109 skaters, 120-139 officials, 150-169 goalies."""
from __future__ import annotations

# skating
CROSS_L, CROSS_R, PIVOT, SHOULDER_CHECK, TIRED, GET_UP = 40, 41, 42, 43, 44, 45
# with the puck
TOE_DRAG, DEKE_OPEN, DEKE_ACROSS, SHOULDER_FAKE, SHIELD, SPIN, ONE_HAND, BETWEEN = 46, 47, 48, 49, 50, 51, 52, 53
# shooting
SLAP_WIND, SLAP, SNAP, BACKHAND, ONE_T_READY, ONE_T, TIP, FAKE_SHOT = 54, 55, 56, 57, 58, 59, 60, 61
# passing
PASS_BACKHAND, SAUCER, DROP, CUSHION, CALL = 62, 63, 64, 65, 66
# the body
CHECK, HIP_CHECK, HIT_BACK, HIT_FLAT, PINNED, LEAN, DIG, KICK, SHOVE, ROLL_OFF, BOX_OUT, SCREEN = 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78
# without the puck
SLIDE_BLOCK, STAND_BLOCK, DIVE_POKE, STICK_LIFT, REACH, LANE_STICK = 79, 80, 81, 82, 83, 84
# against the rules
F_TRIP, F_HOOK, F_HOLD, F_SLASH, F_HIGH, F_CROSS, F_ROUGH, F_INTERFERE, F_BOARD, TRIPPED = 85, 86, 87, 88, 89, 90, 91, 92, 93, 94
COMPLAIN, HEAD_DOWN = 95, 96
# draws and goals
DRAW_WIN, DRAW_TIE, FIST_PUMP, KNEE_SLIDE, GLASS_JUMP, HUG = 97, 98, 99, 100, 101, 102
# fights: no stick, no gloves
GLOVES_OFF, SQUARE, PUNCH_R, PUNCH_L, GRAB, PUNCHED, JERSEYED, ON_TOP, FIGHT_DOWN, ARMS_UP, HELD_BACK = range(103, 114)
# officials
R_TRIP, R_HOOK, R_HOLD, R_SLASH, R_HIGH, R_CROSS, R_ROUGH, R_INTERFERE, R_BOARD, R_WASH, R_DELAY = range(120, 131)
# goalies
G_STACK, G_BLOCKER, G_KICK, G_POKE, G_PUSH_L, G_PUSH_R, G_LOOK, G_POST_L, G_POST_R, G_KNEE_UP, G_PLAY, G_SHOW = range(150, 162)
G_SQUARE, G_PUNCH, G_PUNCHED = 162, 163, 164

FOUL = {"tripping": F_TRIP, "hooking": F_HOOK, "holding": F_HOLD, "slashing": F_SLASH, "high_sticking": F_HIGH, "cross_checking": F_CROSS, "roughing": F_ROUGH,
        "interference": F_INTERFERE, "boarding": F_BOARD, "elbowing": F_ROUGH, "charging": F_BOARD, "kneeing": F_TRIP, "holding_stick": F_HOOK}
HURT = {"tripping": TRIPPED, "hooking": HIT_BACK, "holding": HIT_BACK, "slashing": HEAD_DOWN, "high_sticking": HIT_FLAT, "cross_checking": TRIPPED, "roughing": HIT_BACK,
        "interference": HIT_FLAT, "boarding": HIT_FLAT, "elbowing": HEAD_DOWN, "charging": HIT_FLAT, "kneeing": TRIPPED, "holding_stick": HIT_BACK}
