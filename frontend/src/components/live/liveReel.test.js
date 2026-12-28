import { nextJump, windowFor, stillTrue, findRushes } from "./liveReel";

const shot = (p, extra = {}) => ({ type: "attempt", _p: p, seq: p, chance: "slot", ...extra });

test("full game never skips", () => {
  expect(nextJump([], 0, 500, "full")).toBeNull();
});
test("the TV cut never skips live play", () => {
  expect(nextJump([shot(60, { chance: "high_danger" })], 10, 200, "cut")).toBeNull();
  expect(nextJump([], 10, 200, "cut")).toBeNull();
});
test("jumps to the build-up of the next shot, not to the shot", () => {
  expect(nextJump([shot(60, { chance: "high_danger" })], 10, 200, "key")).toEqual({ to: 54, open: false });
});
test("does not skip while a moment is on, or for a tiny gain", () => {
  expect(nextJump([shot(15, { chance: "high_danger" })], 10, 200, "key")).toBeNull();
  expect(nextJump([shot(21, { chance: "high_danger" })], 10, 200, "key")).toBeNull();
});
test("never runs past what has been received", () => {
  expect(nextJump([], 10, 60, "key")).toEqual({ to: 53, open: true });
});
test("a goal and a miss from the same kind of chance get the same build-up", () => {
  for (const mode of ["cut", "key"]) {
    const a = windowFor(shot(50, { chance: "high_danger" }), mode);
    const b = windowFor({ ...shot(50, { chance: "high_danger" }), type: "goal" }, mode);
    expect(a[0]).toBe(b[0]);
  }
});
test("late lines are dropped by game time", () => {
  const base = { head: 20, speed: 1, dead: false };
  const l = { _t: 19, text: "Pinto feeds Batherson", priority: 1, speaker: "pbp" };
  expect(stillTrue(l, base)).toBe(true);
  expect(stillTrue({ ...l, _t: 14 }, base)).toBe(false);
  expect(stillTrue({ ...l, _t: 14, priority: 3 }, base)).toBe(true);
  expect(stillTrue(l, { ...base, speed: 8 })).toBe(false);
  expect(stillTrue({ ...l, _t: 18 }, { ...base, onIce: new Set(["1"]), names: [["2", "Batherson"]] })).toBe(false);
});
test("a carried zone entry at speed counts as a rush", () => {
  const f = (p, x, z) => ({ _p: p, ph: "play", pk: [x, 0], z, c: "1" });
  expect(findRushes([f(1, 24, "n"), f(1.1, 26.8, "a")], {})).toHaveLength(1);
  expect(findRushes([f(1, 24.9, "n"), f(1.1, 25.6, "a")], {})).toHaveLength(0);
});
