/* Every special move in the live game, painted from the same parts as the basic poses in pixelSkaters.js.
   The numbers match backend/services/live_moves.py: 40-109 skaters, 120-139 officials, 150-169 goalies.

   A move is [frames, speed, paint]. speed: a number plays it once at that many frames a second and holds the end,
   a negative number loops it, "skate" keeps the legs striding with the distance covered.
   paint(S, k, s, r, legs) changes the standing body S for frame k. s = the side his stick is on (+1 left, -1 right),
   r = how far out to that side the puck is. Feet, all in feet: [forward, left, up]. */

const LEAN = (S, x, z = 0, l = 0) => {
  S.chest = [S.chest[0] + x, S.chest[1] + l, S.chest[2] + z];
  S.head = [S.head[0] + x * 1.6, S.head[1] + l * 1.4, S.head[2] + z * 1.15];
};
const LOW = (S, d, wide = 0.95) => {
  S.hip[2] -= d;
  S.chest[2] -= d;
  S.head[2] -= d;
  S.top[2] -= d * 0.8;
  S.low[2] -= d * 0.8;
  S.feet = [[0.1, wide, 0], [-0.1, -wide, 0]];
};
const DOWN = (S, d) => {
  S.hip = [0, 0, 0.7 + d * 1.6];
  S.chest = [1.35, 0.1, 0.8 + d * 2.2];
  S.head = [2.25, 0.15, 1.0 + d * 2.5];
  S.feet = [[-1.6, 0.7, 0.3 + d * 0.4], [-1.8, -0.6, 0.2]];
};
const FREE = (S) => {
  S.blade = null;
};
const STEP = (S, x) => {
  S.feet = [[x, 0.5, 0], [-x * 0.8, -0.55, 0]];
};

export const MOVES = {
  // ── skating
  40: ["CROSS_L", 6, "skate", (S, k, s, r, legs) => { // left turn: the outside skate steps over the inside one
    const c = Math.cos((k * Math.PI) / 3);
    S.feet = [[c * 0.8, 0.25 - Math.max(0, c) * 0.35, 0], [-c * 0.9 + 0.2, 0.45 + Math.max(0, -c) * 0.6, Math.max(0, Math.sin((k * Math.PI) / 3)) * 0.55]];
    LEAN(S, 0.35, -0.25, 0.4);
    S.blade = [3.0, s * r, 0.12];
  }],
  41: ["CROSS_R", 6, "skate", (S, k, s, r) => {
    const c = Math.cos((k * Math.PI) / 3);
    S.feet = [[-c * 0.9 + 0.2, -0.45 - Math.max(0, -c) * 0.6, Math.max(0, Math.sin((k * Math.PI) / 3)) * 0.55], [c * 0.8, -0.25 + Math.max(0, c) * 0.35, 0]];
    LEAN(S, 0.35, -0.25, -0.4);
    S.blade = [3.0, s * r, 0.12];
  }],
  42: ["PIVOT", 3, 9, (S, k, s, r) => {
    LOW(S, 0.4 - k * 0.1, 0.9);
    S.turn = 1;
    S.chest[1] = [-0.5, 0, 0.35][k];
    S.head = [0.5 - k * 0.2, [-0.8, 0, 0.6][k], S.head[2]];
    S.blade = [2.4, s * r, 0.12];
  }],
  43: ["SHOULDER_CHECK", 3, "skate", (S, k, s, r, legs) => { // a look behind him before he gets there
    legs(S);
    LEAN(S, 0.2, 0, 0);
    S.head = [0.35, k % 2 ? 0.75 : -0.75, S.head[2] + 0.1];
    S.chest[1] = k % 2 ? 0.25 : -0.25;
  }],
  44: ["TIRED", 2, -2, (S, k) => { // hands on his knees, blowing hard
    LOW(S, 0.25, 0.75);
    LEAN(S, 0.75, -0.75 - k * 0.12);
    S.low = [0.95, 0.6, 1.75];
    S.top = [0.95, -0.6, 1.75];
    S.blade = [2.6, 1.2, 0.12];
  }],
  45: ["GET_UP", 4, 9, (S, k, s) => {
    const d = [0.1, 0.45, 0.8, 1][k];
    DOWN(S, d * 0.7);
    S.chest = [1.3 - d * 0.7, 0, 1.4 + d * 2.4];
    S.head = [2.0 - d * 0.9, 0, 2.0 + d * 2.8];
    S.hip = [0, 0, 1.1 + d * 1.3];
    S.feet = [[0.7 * d - 0.2, 0.6, 0], [-1.2 + d, -0.55, 0.1]];
    S.low = [1.7, s * 0.7, 0.4 + d * 1.7];
    S.top = [1.2, -s * 0.8, 0.6 + d * 2];
    S.blade = [3.2, s * 1.4, 0.12];
  }],
  // ── with the puck
  46: ["TOE_DRAG", 4, 10, (S, k, s, r) => { // reaches out, then pulls it back into his feet
    STEP(S, 0.7);
    S.blade = [[4.3, 3.6, 2.4, 1.7][k], s * r, 0.12];
    S.low = [[2.2, 1.9, 1.3, 1.0][k], s * 0.9, 2.3 + k * 0.1];
    LEAN(S, [0.6, 0.4, 0.1, -0.1][k], -0.2, -s * k * 0.14);
  }],
  47: ["DEKE_OPEN", 2, 12, (S, k, s, r) => { // shows it wide on the forehand
    LOW(S, 0.2, 0.8);
    S.blade = [2.7, s * Math.max(r, 1.8 + k * 0.7), 0.12];
    S.low = [1.3, s * (1.2 + k * 0.2), 2.4];
    S.top = [1.1, s * 0.15, 2.8];
    LEAN(S, 0.25, -0.1, s * 0.5);
  }],
  48: ["DEKE_ACROSS", 4, 11, (S, k, s, r) => { // and takes it across to the backhand
    const l = [1.6, 0.3, -1.3, -2.3][k];
    STEP(S, k < 2 ? 0.6 : -0.6);
    S.blade = [2.8, s * Math.min(l, r), 0.12];
    S.low = [1.6, s * (0.5 + l * 0.35), 2.35];
    S.top = [1.1, -s * (0.2 - l * 0.15), 3.0];
    LEAN(S, 0.3, -0.15, s * [0.3, 0, -0.35, -0.55][k]);
  }],
  49: ["SHOULDER_FAKE", 4, 11, (S, k, s, r) => { // the body goes one way, the puck stays
    LEAN(S, 0.3, -0.2, [0.5, 0.75, -0.3, -0.7][k]);
    S.feet = [[0.5, 0.75, 0], [-0.3, -0.75, k < 2 ? 0 : 0.25]];
    S.blade = [2.9, s * r, 0.12];
  }],
  50: ["SHIELD", 2, -5, (S, k, s, r) => { // backside out, puck on the far side
    LOW(S, 0.55, 1.1);
    LEAN(S, 0.5, -0.2, s * 0.3);
    S.hip[0] = -0.45;
    S.top = [1.1, -s * 1.2, 2.5];
    S.low = [1.7, s * 0.9, 1.8];
    S.one = true;
    S.blade = [2.9 + k * 0.25, s * r, 0.12];
  }],
  51: ["SPIN", 4, 11, (S, k, s) => {
    LOW(S, 0.45, 0.75);
    const a = (k * Math.PI) / 2.6;
    S.chest = [Math.cos(a) * 0.55, Math.sin(a) * 0.55, S.chest[2]];
    S.head = [Math.cos(a) * 0.9, Math.sin(a) * 0.9, S.head[2]];
    S.blade = [Math.cos(a) * 3, Math.sin(a) * 2.4 + s * 0.8, 0.12];
    S.low = [Math.cos(a) * 1.5, Math.sin(a) * 1.3 + s * 0.4, 2.1];
    S.top = [Math.cos(a) * 1.0, Math.sin(a) * 1.0 - s * 0.4, 2.7];
  }],
  52: ["ONE_HAND", 6, "skate", (S, k, s, r, legs) => { // one hand on the stick, the other arm holds the man off
    legs(S);
    S.top = [1.9, s * 0.4, 2.7];
    S.low = [0.3, -s * 1.75, 3.3];
    S.one = true;
    S.blade = [4.0, s * r, 0.12];
    LEAN(S, 0.3, -0.15, s * 0.2);
  }],
  53: ["BETWEEN", 4, 10, (S, k, s) => { // between his own legs
    S.feet = [[0.5, 1.15, 0], [-0.4, -1.15, 0]];
    LEAN(S, 0.5, -0.5);
    S.low = [0.6, s * 0.4, 1.9];
    S.top = [0.9, -s * 0.3, 2.6];
    S.blade = [[1.4, 0, -1.2, 1.3][k], 0, k === 3 ? 0.7 : 0.12];
  }],
  // ── shooting
  54: ["SLAP_WIND", 3, 10, (S, k, s) => {
    S.blade = [[-0.4, -1.7, -2.3][k], s * 2.2, [1.4, 4.2, 6.2][k]];
    S.low = [[0.4, -0.3, -0.6][k], s * 1.3, [2.8, 3.6, 4.4][k]];
    S.top = [0.8, s * 0.2, [3.2, 3.6, 4.0][k]];
    STEP(S, s > 0 ? -0.75 : 0.75);
    LEAN(S, 0.1, 0, s * 0.25);
  }],
  55: ["SLAP", 5, 15, (S, k, s) => {
    const B = [[-1.6, 2.2, 4.4], [0.6, 1.9, 0.2], [2.6, 1.0, 0.12], [3.4, -0.9, 2.6], [2.2, -1.9, 4.8]][k];
    S.blade = [B[0], s * B[1], B[2]];
    S.low = [0.6 + B[0] * 0.3, s * (0.8 + (B[1] - 1) * 0.25), 2.5 + B[2] * 0.32];
    S.top = [0.95, -s * 0.4, 3.0 + (k > 2 ? 0.5 : 0)];
    S.feet = [[s > 0 ? -0.9 : 1.1, 0.6, s > 0 && k > 2 ? 0.55 : 0], [s > 0 ? 1.1 : -0.9, -0.6, s < 0 && k > 2 ? 0.55 : 0]];
    LEAN(S, 0.1 + k * 0.16, -0.2);
  }],
  56: ["SNAP", 4, 15, (S, k, s) => { // quick, off the front foot
    const B = [[1.4, 1.9, 0.12], [2.6, 1.3, 0.12], [3.7, 0.3, 0.7], [3.7, -0.3, 1.3]][k];
    S.blade = [B[0], s * B[1], B[2]];
    S.low = [1.1 + k * 0.22, s * (0.85 - k * 0.12), 2.35 + k * 0.1];
    S.feet = [[s > 0 ? -0.5 : 1.0, 0.5, k > 1 && s > 0 ? 0.3 : 0], [s > 0 ? 1.0 : -0.5, -0.5, k > 1 && s < 0 ? 0.3 : 0]];
    LEAN(S, 0.15 + k * 0.1, -0.25);
  }],
  57: ["BACKHAND", 4, 12, (S, k, s) => { // off the back of the blade: no wind-up, shoulders turned the other way
    const B = [[0.7, -2.3, 0.12], [2.0, -1.8, 0.12], [3.2, -0.7, 0.6], [3.5, 0.5, 1.5]][k];
    S.blade = [B[0], s * B[1], B[2]];
    S.low = [0.9 + k * 0.3, s * (-0.7 + k * 0.3), 2.4 + k * 0.12];
    S.top = [0.6 + k * 0.15, -s * (1.1 - k * 0.2), 3.1];
    STEP(S, s > 0 ? 0.7 : -0.7);
    LEAN(S, 0.1 + k * 0.08, -0.1, -s * (0.4 - k * 0.1));
  }],
  58: ["ONE_T_READY", 2, 8, (S, k, s) => { // down on one knee's worth of bend, stick cocked, waiting for it
    LOW(S, 0.5, 1.0);
    S.blade = [-1.3 - k * 0.4, s * 2.3, 2.6 + k * 0.9];
    S.low = [0.1, s * 1.3, 2.6 + k * 0.3];
    S.top = [0.8, s * 0.1, 2.9];
    LEAN(S, 0.2, 0, s * 0.2);
  }],
  59: ["ONE_T", 5, 16, (S, k, s) => { // back knee to the ice, all of his weight through it
    LOW(S, 0.7, 0.7);
    const B = [[-1.0, 2.2, 2.6], [0.9, 1.8, 0.15], [2.9, 0.9, 0.12], [3.5, -1.1, 2.0], [2.4, -2.0, 4.0]][k];
    S.blade = [B[0], s * B[1], B[2]];
    S.low = [0.7 + B[0] * 0.3, s * (0.8 + (B[1] - 1) * 0.2), 2.0 + B[2] * 0.3];
    S.top = [0.95, -s * 0.4, 2.6];
    S.feet = [[s > 0 ? -1.4 : 1.1, 0.6, 0], [s > 0 ? 1.1 : -1.4, -0.6, 0]];
    LEAN(S, 0.2 + k * 0.12, -0.1);
  }],
  60: ["TIP", 3, 13, (S, k, s) => {
    LOW(S, 0.3, 0.95);
    S.blade = [2.2, s * [2.4, 2.0, 1.2][k], [1.6, 1.0, 0.5][k]];
    S.low = [1.2, s * 1.2, 2.5];
    LEAN(S, 0.2, 0, s * 0.2);
  }],
  61: ["FAKE_SHOT", 4, 11, (S, k, s, r) => { // up it goes, and he keeps it
    S.blade = [[0.2, -0.9, 1.4, 2.8][k], s * [1.9, 2.1, 1.7, r][k], [1.3, 2.7, 0.8, 0.12][k]];
    S.low = [[0.7, 0.2, 1.0, 1.5][k], s * 1.1, [2.8, 3.2, 2.6, 2.4][k]];
    STEP(S, s > 0 ? -0.6 : 0.6);
    LEAN(S, 0.1, -0.1, s * 0.2);
  }],
  // ── passing
  62: ["PASS_BACKHAND", 3, 12, (S, k, s) => {
    S.blade = [[1.2, 2.5, 3.4][k], -s * [2.0, 1.5, 0.6][k], k === 2 ? 0.5 : 0.12];
    S.low = [1.0 + k * 0.35, -s * (0.6 - k * 0.2), 2.4];
    S.top = [0.6, -s * 1.0, 3.0];
    LEAN(S, 0.15, 0, -s * 0.35);
  }],
  63: ["SAUCER", 4, 12, (S, k, s) => { // scoops under it, blade finishes high and open
    S.blade = [[1.0, 2.4, 3.3, 3.5][k], s * [1.7, 1.2, 0.5, 0][k], [0.12, 0.2, 1.4, 2.4][k]];
    S.low = [0.9 + k * 0.35, s * 0.8, 2.3 + k * 0.28];
    LEAN(S, 0.1, 0.1);
  }],
  64: ["DROP", 3, 9, (S, k, s) => { // leaves it behind him and goes on through
    S.blade = [[1.8, 0.4, -0.9][k], s * 1.3, 0.12];
    S.low = [[1.3, 0.5, 0][k], s * 1.0, 2.3];
    S.head[1] = s * 0.35 * k;
    STEP(S, 0.8);
  }],
  65: ["CUSHION", 3, 14, (S, k, s) => { // gives with it as it lands
    S.blade = [[3.5, 2.8, 2.2][k], s * [1.7, 1.6, 1.4][k], 0.12];
    S.low = [[1.8, 1.5, 1.2][k], s * 0.9, 2.3];
    LEAN(S, 0.3 - k * 0.12, -0.15);
  }],
  66: ["CALL", 2, -5, (S, k, s) => { // stick on the ice, banging for it
    S.blade = [3.0, s * 2.0, k ? 0.9 : 0.12];
    S.low = [1.5, s * 1.1, k ? 2.8 : 2.4];
    S.head = [0.9, s * 0.35, S.head[2]];
  }],
  // ── the body
  67: ["CHECK", 4, 12, (S, k, s) => { // drives the shoulder up and through
    LOW(S, [0.7, 0.35, 0.1, 0.2][k], 0.8);
    LEAN(S, [0.3, 0.9, 1.0, 0.6][k], 0, -s * 0.35);
    S.feet = [[0.9, 0.5, 0], [-1.0, -0.6, k === 1 || k === 2 ? 0.35 : 0]];
    S.low = [1.7, s * 0.4, 3.2];
    S.top = [1.7, -s * 0.5, 3.4];
    S.blade = [1.6, s * 2.4, 1.6];
  }],
  68: ["HIP_CHECK", 3, 10, (S, k, s) => {
    S.hip = [0.6 + k * 0.4, -s * 0.8, 2.1];
    S.chest = [0.3, s * 0.5, 2.7];
    S.head = [0.4, s * 1.4, 3.1];
    S.feet = [[-0.4, 0.8, 0], [-0.5, -0.8, 0]];
    S.low = [0.8, s * 1.7, 1.8];
    S.top = [0.9, s * 0.9, 2.1];
    S.blade = [1.5, s * 3.1, 0.12];
  }],
  69: ["HIT_BACK", 3, 9, (S, k, s) => { // knocked off his line, arms out for balance
    LEAN(S, [-0.7, -1.0, -0.5][k], -0.1, [0.2, 0.4, 0.2][k]);
    S.feet = [[0.9, 0.7, 0.35 - k * 0.1], [-0.5, -0.8, 0]];
    S.low = [0.6, s * 1.9, 3.5];
    S.top = [0.4, -s * 1.8, 3.7];
    S.one = true;
    S.blade = [1.6, s * 3.4, 1.8 - k * 0.5];
  }],
  70: ["HIT_FLAT", 4, 9, (S, k, s) => { // feet go out from under him, down on his back
    const z = [2.4, 1.6, 0.8, 0.7][k];
    S.hip = [0, 0, z];
    S.chest = [-1.3, 0, z + [0.8, 0.3, 0.1, 0][k]];
    S.head = [-2.3, 0.1, z + [1.3, 0.4, 0.15, 0.1][k]];
    S.feet = [[1.5, 0.7, [1.2, 1.8, 1.0, 0.2][k]], [1.3, -0.7, [0.6, 1.4, 0.6, 0.1][k]]];
    S.low = [-0.8, s * 1.8, z + 0.3];
    S.top = [-1.0, -s * 1.8, z + 0.3];
    S.blade = [0.6, s * 3.2, 0.2];
  }],
  71: ["PINNED", 2, -6, (S, k, s, r) => { // chest to the glass, puck in his skates
    LOW(S, 0.3, 1.0);
    LEAN(S, 0.45, 0, k * 0.24 - 0.12);
    S.low = [1.3, s * 1.1, 3.6];
    S.top = [1.3, -s * 1.1, 3.7];
    S.head = [0.95, k ? 0.5 : -0.5, S.head[2]];
    S.blade = [1.2, s * 1.9, 0.12];
  }],
  72: ["LEAN", 2, -6, (S, k, s) => { // legs driving, forearm in his back
    LOW(S, 0.35, 0.7);
    LEAN(S, 1.0 + k * 0.15, -0.15);
    S.feet = [[-0.9, 0.6, 0], [-1.3 + k * 0.4, -0.6, 0]];
    S.low = [2.1, s * 0.5, 3.3];
    S.top = [2.1, -s * 0.6, 3.5];
    S.blade = [2.4, s * 2.0, 0.12];
  }],
  73: ["DIG", 4, -9, (S, k, s) => { // head down, hacking it loose
    LOW(S, 0.7, 1.0);
    LEAN(S, 0.8, -0.45);
    S.low = [1.8, s * 0.6, 1.7];
    S.top = [1.4, -s * 0.4, 2.4];
    S.blade = [[2.6, 3.4, 2.9, 2.2][k], s * [0.9, 0.3, -0.5, 0.2][k], k === 0 ? 0.5 : 0.12];
  }],
  74: ["KICK", 3, -7, (S, k, s) => { // finds it with his feet
    S.feet = [[[0, 0.9, 0.4][k], 0.3, k === 1 ? 0.3 : 0], [-0.4, -0.7, 0]];
    LEAN(S, 0.35, -0.25);
    S.head[2] -= 0.25;
    S.blade = [2.0, s * 1.9, 0.12];
  }],
  75: ["SHOVE", 3, -7, (S, k, s) => {
    LEAN(S, 0.4 + k * 0.3, -0.1);
    S.feet = [[0.6, 0.6, 0], [-0.8, -0.6, 0]];
    S.low = [[1.1, 2.0, 2.5][k], s * 0.7, 3.5];
    S.top = [[1.1, 2.0, 2.5][k], -s * 0.7, 3.5];
    S.blade = [1.8, s * 2.7, 2.6];
  }],
  76: ["ROLL_OFF", 4, 10, (S, k, s, r) => { // spins off the man and goes
    LOW(S, 0.5 - k * 0.12, 0.85);
    LEAN(S, 0.4, -0.1, s * [0.7, 0.4, -0.2, -0.5][k]);
    S.head[1] = -s * 0.5;
    S.low = [1.5, s * 0.9, 2.1];
    S.blade = [2.6, s * r, 0.12];
  }],
  77: ["BOX_OUT", 2, -4, (S, k, s) => { // seat into the forward, stick across him
    LOW(S, 0.6, 1.25);
    S.hip[0] = -0.4 - k * 0.12;
    LEAN(S, 0.25, 0.05);
    S.low = [1.2, s * 1.3, 2.6];
    S.top = [1.1, -s * 1.2, 2.7];
    S.blade = [2.2, s * 2.5, 0.3];
  }],
  78: ["SCREEN", 3, -3, (S, k, s) => { // planted in front, swaying, stick ready for the tip
    LOW(S, 0.45, 1.2);
    LEAN(S, 0.2, 0, (k - 1) * 0.32);
    S.low = [1.4, s * 1.0, 2.1];
    S.blade = [2.4, s * 2.0, 0.12 + (k === 1 ? 0.35 : 0)];
  }],
  // ── without the puck
  79: ["SLIDE_BLOCK", 3, 11, (S, k, s) => { // full length across the lane
    const z = [1.7, 0.9, 0.6][k];
    S.hip = [0, 0.2, z];
    S.chest = [0.3, 1.5, z + 0.25];
    S.head = [0.4, 2.4, z + 0.5];
    S.feet = [[0.1, -1.6, 0.3], [0.3, -2.1, 0.15]];
    S.low = [1.1, 2.3, 0.5];
    S.top = [0.8, 1.0, 0.7];
    S.blade = [1.6, 3.4, 0.12];
  }],
  80: ["STAND_BLOCK", 2, 10, (S, k, s) => { // knees together, square to it
    LOW(S, 0.75, 0.42);
    LEAN(S, 0.2, 0.1);
    S.low = [0.9, s * 0.95, 2.0];
    S.top = [0.9, -s * 0.95, 2.0];
    S.head[1] = s * 0.35 * k;
    S.blade = [1.7, s * 2.0, 0.12];
  }],
  81: ["DIVE_POKE", 3, 10, (S, k, s) => {
    DOWN(S, [0.6, 0.2, 0][k]);
    S.top = [3.0, s * 0.3, 0.6];
    S.low = [2.0, -s * 1.3, 0.5];
    S.one = true;
    S.blade = [5.0 + k * 0.5, s * 0.5, 0.12];
  }],
  82: ["STICK_LIFT", 3, 11, (S, k, s) => {
    LOW(S, 0.4, 0.9);
    LEAN(S, 0.5, -0.1);
    S.blade = [3.4, s * [0.9, 0.7, 0.5][k], [0.2, 1.2, 2.2][k]];
    S.low = [1.8, s * 0.6, 2.0 + k * 0.35];
    S.top = [1.2, -s * 0.4, 2.5];
  }],
  83: ["REACH", 6, "skate", (S, k, s, r, legs) => { // one hand, all the stick he has
    legs(S);
    LEAN(S, 0.5, -0.4);
    S.top = [2.4, s * 0.45, 2.3];
    S.low = [0.2, -s * 1.3, 3.0];
    S.one = true;
    S.blade = [5.0, s * (k % 2 ? 0.8 : 0.2), 0.12];
  }],
  84: ["LANE_STICK", 2, -3, (S, k, s) => { // low, stick flat in the passing lane
    LOW(S, 0.5, 1.1);
    S.top = [1.4, s * 0.9, 2.1];
    S.low = [0.6, -s * 1.2, 2.6];
    S.one = true;
    S.blade = [3.0, s * (3.0 + k * 0.4), 0.12];
    S.head[1] = s * 0.25;
  }],
  // ── against the rules
  85: ["F_TRIP", 3, 9, (S, k, s) => { // the stick goes between his feet and takes them away
    LOW(S, 0.6, 0.9);
    LEAN(S, 0.8, -0.4);
    S.low = [2.0, s * 0.4, 1.4];
    S.blade = [4.2, s * [1.4, 0, -1.8][k], 0.5];
  }],
  86: ["F_HOOK", 4, -7, (S, k, s) => { // blade round his waist, hauling back
    const x = [0, -0.4, -0.8, -0.3][k];
    LEAN(S, -0.4 + x * 0.4, -0.2);
    STEP(S, 0.9);
    S.low = [1.7 + x, s * 0.4, 3.0];
    S.top = [0.8 + x, -s * 0.2, 3.0];
    S.blade = [3.9 + x, s * 0.2, 3.0];
  }],
  87: ["F_HOLD", 4, -6, (S, k, s) => { // a fistful of sweater
    LEAN(S, 0.1 - (k % 2) * 0.35, 0);
    STEP(S, 0.8);
    S.low = [2.3 - (k % 2) * 0.5, s * 0.5, 3.6];
    S.top = [2.2 - (k % 2) * 0.5, -s * 0.5, 3.9];
    S.blade = [0.5, s * 2.7, 0.3];
  }],
  88: ["F_SLASH", 4, 11, (S, k, s) => { // a two-hander down across the arms
    S.blade = [[0.4, 1.8, 3.6, 3.3][k], s * [1.9, 1.3, 0.3, -0.7][k], [6.4, 5.4, 2.9, 1.3][k]];
    S.low = [[0.6, 1.1, 1.8, 1.7][k], s * 0.7, [5.0, 4.5, 3.2, 2.6][k]];
    S.top = [[0.5, 0.8, 1.3, 1.2][k], -s * 0.2, [4.5, 4.1, 3.0, 2.7][k]];
    STEP(S, 0.8);
    LEAN(S, k * 0.14, -k * 0.08);
  }],
  89: ["F_HIGH", 3, 10, (S, k, s) => { // stick up in his face
    S.blade = [3.5, s * [0.6, 0, -0.5][k], [4.0, 5.2, 5.6][k]];
    S.low = [2.0, s * 0.4, [3.4, 4.2, 4.5][k]];
    S.top = [1.2, -s * 0.4, 3.4];
    STEP(S, 0.8);
  }],
  90: ["F_CROSS", 4, 10, (S, k, s) => { // both hands, shaft into his back
    const x = [1.0, 1.9, 2.6, 2.1][k];
    S.low = [x, s * 1.0, 3.9];
    S.top = [x, -s * 0.9, 3.9];
    S.blade = [x + 0.2, s * 2.8, 3.8];
    LEAN(S, 0.2 + k * 0.2, -0.1);
    STEP(S, 1.0);
  }],
  91: ["F_ROUGH", 4, -8, (S, k, s) => { // a glove in the face
    S.low = [k % 2 ? 2.6 : 1.0, s * 0.5, 4.7];
    S.top = [k % 2 ? 1.0 : 2.4, -s * 0.5, 4.5];
    LEAN(S, 0.4, 0);
    STEP(S, 0.8);
    S.blade = null;
  }],
  92: ["F_INTERFERE", 3, 9, (S, k, s) => { // steps across a man who does not have it
    LOW(S, 0.25, 0.9);
    LEAN(S, 0.5, 0, -s * [0.3, 0.7, 0.5][k]);
    S.feet = [[0.7, 1.0, 0], [0.5, -1.0, 0]];
    S.low = [1.9, s * 0.2, 3.6];
    S.top = [1.7, -s * 0.9, 3.6];
    S.blade = [1.4, s * 2.6, 2.2];
  }],
  93: ["F_BOARD", 4, 11, (S, k, s) => { // from behind, into the wall
    LEAN(S, [0.4, 1.2, 1.4, 0.8][k], -0.15);
    S.feet = [[-0.4, 0.6, k ? 0.3 : 0], [-1.4, -0.6, 0]];
    S.low = [2.8, s * 0.7, 3.9];
    S.top = [2.8, -s * 0.7, 4.0];
    S.blade = [2.6, s * 2.6, 3.6];
  }],
  94: ["TRIPPED", 4, 9, (S, k, s) => { // over he goes, arms first
    const d = [0.95, 0.5, 0.12, 0][k];
    DOWN(S, d);
    S.feet = [[-1.7, 0.5, 0.5 + (k === 1 ? 1.3 : 0.2)], [-1.9, -0.6, 0.3 + (k === 1 ? 0.9 : 0.1)]];
    S.low = [2.7, s * 1.2, 0.5 + d * 2];
    S.top = [2.7, -s * 1.2, 0.5 + d * 2];
    S.blade = [4.6, s * 2.6, 0.15];
  }],
  95: ["COMPLAIN", 4, -4, (S, k, s) => { // both arms out at the referee
    const u = k % 2 ? 0.5 : 0;
    S.low = [0.9, s * 1.9, 3.9 + u];
    S.top = [0.9, -s * 1.9, 3.9 + u];
    S.one = true;
    S.blade = [1.2, s * 3.6, 1.4 + u];
    S.head = [0.95, k > 1 ? 0.3 : -0.3, 5.2];
  }],
  96: ["HEAD_DOWN", 2, 4, (S, k, s) => { // bent over: hurt, or just scored on
    LEAN(S, 0.7, -0.5 - k * 0.15);
    S.low = [1.3, s * 0.3, 2.6];
    S.top = [1.3, -s * 0.3, 2.7];
    S.blade = [2.4, s * 1.6, 0.12];
  }],
  // ── draws and goals
  97: ["DRAW_WIN", 3, 12, (S, k, s) => { // sweeps it back between his skates
    LOW(S, 0.75, 1.1);
    LEAN(S, 0.6, -0.6);
    S.low = [1.7 - k * 0.4, s * 0.5, 1.5];
    S.blade = [[3.1, 1.7, 0][k], s * [0.5, 0.9, 0.4][k], 0.12];
  }],
  98: ["DRAW_TIE", 2, -7, (S, k, s) => { // locked up, shoulder in, boots at it
    LOW(S, 0.7, 1.1);
    LEAN(S, 1.0, -0.4, k * 0.2 - 0.1);
    S.low = [2.0, s * 0.5, 2.2];
    S.top = [1.8, -s * 0.6, 2.6];
    S.feet[k] = [0.8, k ? -0.5 : 0.5, 0.15];
    S.blade = [2.6, s * 1.0, 0.12];
  }],
  99: ["FIST_PUMP", 4, -6, (S, k, s) => {
    const u = [0, 0.9, 1.4, 0.5][k];
    S.low = [1.1, s * 1.1, 4.2 + u];
    S.top = [0.5, -s * 1.2, 2.8];
    S.one = true;
    S.blade = [1.6, -s * 2.6, 0.6];
    S.feet = [[0.8, 0.5, 0.6], [-0.3, -0.5, 0]];
    LEAN(S, -0.15, 0);
  }],
  100: ["KNEE_SLIDE", 2, -4, (S, k, s) => {
    S.hip = [-0.3, 0, 1.35];
    S.chest = [-0.3, 0, 2.8];
    S.head = [-0.35, 0, 3.9];
    S.feet = [[-1.3, 0.55, 0.15], [-1.3, -0.55, 0.15]];
    S.low = [0.1, s * 1.7, 4.4 + k * 0.4];
    S.top = [0.1, -s * 1.7, 4.4 + k * 0.4];
    S.one = true;
    S.blade = [0.3, s * 3.4, 5.6 + k * 0.4];
  }],
  101: ["GLASS_JUMP", 4, -7, (S, k, s) => {
    const z = [0, 0.9, 1.3, 0.6][k];
    [S.hip, S.chest, S.head].forEach((p) => { p[2] += z; });
    S.feet = [[-0.2, 0.5, z], [-0.7, -0.5, z + 0.4]];
    S.low = [1.4, s * 0.9, 5.4 + z];
    S.top = [1.4, -s * 0.9, 5.4 + z];
    S.one = true;
    S.blade = [0.8, s * 2.3, 6.8 + z];
  }],
  102: ["HUG", 2, -3, (S, k, s) => {
    LEAN(S, 0.5, 0, k * 0.16);
    S.low = [2.0, s * 0.8, 4.2];
    S.top = [2.0, -s * 0.8, 4.4];
    S.blade = [1.4, s * 2.2, 5.6];
  }],
  // ── officials: what each call looks like
  120: ["R_TRIP", 2, -4, (S, k) => { S.feet[0] = [0.9, 0.4, 0.7]; S.low = [1.1, 0.5, k ? 1.7 : 2.5]; S.top = [0.4, -1.1, 2.6]; }],
  121: ["R_HOOK", 3, -5, (S, k) => { const x = 2.4 - k * 0.6; S.low = [x, 0.5, 3.2]; S.top = [x, -0.5, 3.2]; }],
  122: ["R_HOLD", 2, -2, (S) => { S.low = [1.5, 0.15, 3.7]; S.top = [1.2, -0.1, 3.2]; }],
  123: ["R_SLASH", 2, -5, (S, k) => { S.top = [2.0, -0.4, 3.2]; S.low = [1.6, 0.4, k ? 3.5 : 4.6]; }],
  124: ["R_HIGH", 2, -3, (S, k) => { S.low = [1.1, 0.15, 4.9]; S.top = [1.1, -0.15, 5.5 + k * 0.2]; }],
  125: ["R_CROSS", 2, -4, (S, k) => { const x = k ? 2.5 : 1.1; S.low = [x, 0.6, 3.8]; S.top = [x, -0.6, 3.8]; }],
  126: ["R_ROUGH", 2, -4, (S, k) => { S.low = [0.7, k ? 2.7 : 1.2, 3.9]; S.top = [0.4, -1.1, 2.6]; }],
  127: ["R_INTERFERE", 1, 1, (S) => { S.low = [1.3, -0.65, 4.0]; S.top = [1.3, 0.65, 3.7]; }],
  128: ["R_BOARD", 2, -4, (S, k) => { S.low = [1.5, k ? 0.2 : 1.1, 3.7]; S.top = [1.5, -0.2, 3.6]; }],
  129: ["R_WASH", 3, -5, (S, k) => { const l = [0.5, 1.6, 2.5][k]; S.low = [0.9, l, 3.7]; S.top = [0.9, -l, 3.7]; }],
  130: ["R_DELAY", 2, -3, (S, k) => { S.low = [1.0 + k * 0.4, 1.9, 3.7]; S.top = [0.4, -1.1, 2.6]; }],
};

/* Goalies. G has hip, chest, head, knees, feet, glove (left), block (right), blade. */
const PADS = (G, z = 1.45) => {
  G.hip = [-0.1, 0, z];
  G.chest = [0.35, 0, z + 1.5];
  G.head = [0.6, 0, z + 2.5];
  G.knees = [[0.65, 0.6, 0.6], [0.65, -0.6, 0.6]];
  G.feet = [[0.25, 2.3, 0.5], [0.25, -2.3, 0.5]];
};
// ── fights: gloves and sticks are on the ice
Object.assign(MOVES, {
  103: ["GLOVES_OFF", 4, 9, (S, k, s) => { // shakes them off, one hand and then the other
    FREE(S);
    S.low = [[1.6, 1.9, 1.3, 1.5][k], s * [1.2, 1.7, 1.0, 0.9][k], [3.0, 3.6, 3.4, 4.0][k]];
    S.top = [[1.6, 1.3, 1.9, 1.5][k], -s * [1.2, 1.0, 1.7, 0.9][k], [3.0, 3.4, 3.6, 4.0][k]];
    LEAN(S, 0.2);
    STEP(S, 0.5);
  }],
  104: ["SQUARE", 4, -5, (S, k, s) => { // fists up, looking for an opening
    FREE(S);
    const b = [0, 0.18, 0.05, -0.12][k];
    S.low = [1.7 + b, s * 0.8, 4.3 + b];
    S.top = [1.45 - b, -s * 0.75, 4.5 - b];
    LEAN(S, 0.1, -0.15 + b * 0.5, b);
    S.feet = [[0.75, 0.6, 0], [-0.7, -0.65, 0]];
  }],
  105: ["PUNCH_R", 4, 13, (S, k, s) => { // cocks it, throws it, over the top
    FREE(S);
    const f = [-0.9, 1.6, 3.2, 1.9][k];
    S.low = [f, s * [1.5, 1.2, 0.2, 0.5][k], [5.0, 5.4, 4.8, 4.3][k]];
    S.top = [1.9, -s * 0.8, 3.8];
    LEAN(S, [-0.3, 0.3, 0.75, 0.4][k], 0, -s * [0.3, 0, 0.35, 0.1][k] * -1);
    S.feet = [[0.9, 0.7, 0], [-1.0, -0.7, 0]];
  }],
  106: ["PUNCH_L", 4, 13, (S, k, s) => { // an uppercut with the other one
    FREE(S);
    S.top = [[0.2, 1.4, 2.6, 2.1][k], -s * [1.3, 0.9, 0.2, 0.4][k], [2.6, 3.0, 4.9, 5.4][k]];
    S.low = [1.9, s * 0.8, 3.9];
    LEAN(S, [-0.1, 0.2, 0.5, 0.2][k], 0, s * [0.35, 0.1, -0.3, -0.1][k]);
    S.feet = [[0.8, 0.75, 0], [-0.9, -0.7, 0]];
  }],
  107: ["GRAB", 4, -6, (S, k, s) => { // a fistful of sweater, pulling him around
    FREE(S);
    const t = [0.3, -0.15, -0.35, 0.1][k];
    S.low = [2.35, s * 0.85, 4.1 + t * 0.4];
    S.top = [2.3, -s * 0.8, 3.7 - t * 0.4];
    LEAN(S, 0.45 + t * 0.4, -0.2, t * 0.8);
    S.feet = [[0.6 + t, 0.85, 0], [-0.9, -0.8, 0]];
  }],
  108: ["PUNCHED", 3, 11, (S, k, s) => { // the head snaps back
    FREE(S);
    S.chest = [[0.2, -0.35, 0.1][k], -s * 0.2, 3.95];
    S.head = [[-0.3, -0.95, 0][k], -s * [0.5, 0.8, 0.2][k], [5.1, 4.8, 4.95][k]];
    S.low = [1.5, s * 1.1, 3.7];
    S.top = [1.7, -s * 0.9, 3.5];
    S.feet = [[0.5, 0.8, 0], [-0.9, -0.7, 0]];
  }],
  109: ["JERSEYED", 2, -7, (S, k, s) => { // his own sweater over his head
    FREE(S);
    LOW(S, 0.5, 0.95);
    S.chest = [1.35, k * 0.25, 3.0];
    S.head = [2.05, k * 0.3, 2.85];
    S.low = [2.3, s * 0.8, 2.5 + k * 0.4];
    S.top = [2.3, -s * 0.8, 2.7 - k * 0.3];
  }],
  110: ["ON_TOP", 2, -5, (S, k, s) => { // on top of him, still throwing
    FREE(S);
    S.hip = [0, 0, 1.3];
    S.chest = [0.85, 0, 2.45];
    S.head = [1.4, 0, 3.2];
    S.feet = [[-0.9, 1.0, 0.1], [-1.0, -0.95, 0.1]];
    S.low = k ? [2.2, s * 0.4, 1.0] : [0.6, s * 1.2, 3.9];
    S.top = [1.9, -s * 0.6, 1.2];
  }],
  111: ["FIGHT_DOWN", 3, 9, (S, k, s) => { // flat on his back, covering up
    FREE(S);
    DOWN(S, [0.8, 0.35, 0][k]);
    S.low = [2.5, s * 0.6, 1.7];
    S.top = [2.4, -s * 0.6, 1.7];
  }],
  112: ["ARMS_UP", 2, -4, (S, k, s) => { // to the crowd: get up!
    FREE(S);
    S.low = [0.5, s * 1.6, 5.2 + k * 0.9];
    S.top = [0.5, -s * 1.6, 5.2 + k * 0.9];
    S.head = [0.7, 0, 5.2];
  }],
  113: ["HELD_BACK", 2, -3, (S, k, s) => { // a linesman has him, and he is still talking
    FREE(S);
    LEAN(S, 0.4 + k * 0.2, -0.1, k ? 0.2 : -0.2);
    S.low = [1.8 + k * 0.7, s * 0.6, 4.2];
    S.top = [0.2, -s * 1.1, 2.6];
  }],
});

export const SAVES = {
  150: ["G_STACK", 3, 11, (G, k) => { // both pads stacked, sliding across
    const z = [1.5, 0.9, 0.7][k];
    G.hip = [0, -0.4, z];
    G.chest = [0.1, -1.6, z + 0.5];
    G.head = [0.3, -2.4, z + 1.0];
    G.knees = [[0.4, 0.9, 1.5], [0.4, 0.8, 0.5]];
    G.feet = [[0.3, 2.5, 1.6], [0.3, 2.4, 0.5]];
    G.glove = [0.8, -0.6, 2.3];
    G.block = [0.9, -2.3, 0.7];
    G.blade = [1.8, -1.6, 0.15];
  }],
  151: ["G_BLOCKER", 2, 12, (G, k) => { G.block = [0.9, -2.0 - k * 0.5, 3.6 + k * 0.5]; G.blade = [1.6, -3.3, 2.4 + k]; G.chest[1] = -0.3; G.head[1] = -0.3; }],
  152: ["G_KICK", 3, 12, (G, k) => { PADS(G); G.feet[1] = [0.9 + k * 0.3, -2.4 - k * 0.45, 0.6]; G.knees[1] = [0.9, -0.95, 0.75]; G.chest[1] = 0.25; G.glove = [1.0, 1.7, 2.5]; G.block = [1.0, -1.5, 2.1]; G.blade = [2.0, -0.4, 0.15]; }],
  153: ["G_POKE", 3, 12, (G, k) => { PADS(G, 1.7); G.block = [1.6 + k * 0.8, -0.7, 1.6]; G.blade = [3.6 + k * 1.1, -0.4, 0.15]; G.chest[0] = 0.8 + k * 0.2; G.head[0] = 1.3 + k * 0.25; }],
  154: ["G_PUSH_L", 2, -6, (G, k) => { G.feet = [[0.3, 1.5 + k * 0.5, 0.1], [-0.2, -1.6, 0.1]]; G.knees = [[0.7, 1.1, 1.4], [0.4, -1.0, 1.2]]; G.chest[1] = 0.35; G.head[1] = 0.5; }],
  155: ["G_PUSH_R", 2, -6, (G, k) => { G.feet = [[-0.2, 1.6, 0.1], [0.3, -1.5 - k * 0.5, 0.1]]; G.knees = [[0.4, 1.0, 1.2], [0.7, -1.1, 1.4]]; G.chest[1] = -0.35; G.head[1] = -0.5; }],
  156: ["G_LOOK", 2, -3, (G, k) => { const l = k ? 0.75 : -0.75; G.chest = [0.6, l * 0.6, 3.35]; G.head = [1.1, l, 4.2]; }], // round the screen
  157: ["G_POST_L", 1, 1, (G) => { G.hip = [-0.1, 0.4, 1.9]; G.chest = [0.3, 0.7, 3.4]; G.head = [0.5, 1.0, 4.4]; G.knees = [[0.6, 1.1, 1.7], [0.6, -0.5, 0.6]]; G.feet = [[0.1, 1.3, 0.1], [0.2, -2.1, 0.45]]; G.glove = [0.7, 1.7, 2.9]; }],
  158: ["G_POST_R", 1, 1, (G) => { G.hip = [-0.1, -0.4, 1.9]; G.chest = [0.3, -0.7, 3.4]; G.head = [0.5, -1.0, 4.4]; G.knees = [[0.6, 0.5, 0.6], [0.6, -1.1, 1.7]]; G.feet = [[0.2, 2.1, 0.45], [0.1, -1.3, 0.1]]; G.block = [0.7, -1.7, 2.6]; }],
  159: ["G_KNEE_UP", 2, 8, (G, k) => { PADS(G, 1.6 + k * 0.4); G.knees[0] = [0.8, 0.8, 1.6]; G.feet[0] = [0.4, 1.0, 0.1]; }],
  160: ["G_PLAY", 3, 11, (G, k) => { G.glove = [1.5, -0.6, 2.7]; G.block = [1.3, -1.2, 2.6]; G.blade = [2.2 + k * 0.6, [-1.8, -0.4, 0.9][k], 0.15]; G.chest[0] = 0.75; G.head[0] = 1.2; }],
  162: ["G_SQUARE", 2, -4, (G, k) => { G.blade = null; G.glove = [1.6, 0.9, 4.2 + k * 0.2]; G.block = [1.5, -0.9, 4.4 - k * 0.2]; G.chest[0] = 0.6; }], // blocker, trapper and stick thrown away
  163: ["G_PUNCH", 3, 11, (G, k) => { G.blade = null; G.block = [[-0.6, 2.0, 3.0][k], [-1.5, -0.8, -0.1][k], [4.9, 5.1, 4.5][k]]; G.glove = [1.8, 0.8, 3.7]; G.chest[0] = [0.1, 0.7, 1.1][k]; G.head[0] = [0.4, 1.2, 1.7][k]; }],
  164: ["G_PUNCHED", 2, 9, (G, k) => { G.blade = null; G.chest = [-0.3, 0.2, 3.7]; G.head = [-0.9 + k * 0.4, 0.7, 4.6]; G.glove = [1.3, 1.2, 3.6]; G.block = [1.3, -1.2, 3.5]; }],
  161: ["G_SHOW", 1, 1, (G) => { G.glove = [1.0, 2.2, 4.3]; }], // holds it up for the referee
};

export const isGoalie = (pose) => (pose >= 20 && pose < 30) || pose >= 150;
export const MOVE_FRAMES = Object.fromEntries([...Object.entries(MOVES), ...Object.entries(SAVES)].map(([k, m]) => [k, m[1]]));

/** Which frame of a special move to show. */
export function moveFrame(pose, age, travelled) {
  const m = MOVES[pose] || SAVES[pose];
  if (m[2] === "skate") return Math.floor(travelled / 2.3) % m[1];
  const i = Math.floor(age * Math.abs(m[2]));
  return m[2] < 0 ? i % m[1] : Math.max(0, Math.min(m[1] - 1, i));
}

const CALLS = { tripping: 120, hooking: 121, holding: 122, slashing: 123, high_sticking: 124, cross_checking: 125, roughing: 126, interference: 127, boarding: 128, no_call: 129, delay: 130, delay_of_game: 130 };
/** The arm signal for a call, or null when there is none to show. */
export const signalFor = (infraction) => CALLS[infraction] || null;
