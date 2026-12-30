import { TAPE_BACK, netCam, openTape, runTape } from "./tape";

const frames = (a, b) => Array.from({ length: Math.round((b - a) * 10) + 1 }, (_, i) => ({ _p: a + i / 10 }));

test("the tape ends at the live picture, never past it", () => {
  const R = openTape(frames(0, 140), 120);
  expect(R.to).toBe(120);
  expect(R.from).toBe(120 - TAPE_BACK);
  R.rate = 1;
  for (let i = 0; i < 100; i += 1) runTape(R, 0.1);
  expect(R.t).toBe(120);
  expect(R.run).toBe(false);
});

test("it opens just before what happened last, and hides what has not been shown", () => {
  const ev = [
    { type: "goal", _p: 110, seq: 1, shooter_name: "Tim Stutzle", side: "home" },
    { type: "attempt", outcome: "MISSED", _p: 115, seq: 2 },
    { type: "goal", _p: 125, seq: 3, shooter_name: "Late Goal" },
  ];
  const R = openTape(frames(0, 140), 120, ev);
  expect(R.moments.map((m) => `${m.word} ${m.who}`)).toEqual(["Goal Stutzle"]);
  expect(R.t).toBe(106);
});

test("nothing recorded yet, nothing to open", () => {
  expect(openTape([], 0)).toBe(null);
  expect(openTape(frames(0, 5), 0.5)).toBe(null);
});

test("stopped tape stays put and the net camera does not flip at centre", () => {
  const R = openTape(frames(0, 60), 50);
  R.run = false;
  const t = R.t;
  runTape(R, 1);
  expect(R.t).toBe(t);
  expect(netCam(R, [60, 5]).x).toBeGreaterThan(0);
  expect(netCam(R, [-5, 5]).x).toBeGreaterThan(0);
  expect(netCam(R, [-40, 5]).x).toBeLessThan(0);
});
