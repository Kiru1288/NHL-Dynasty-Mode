import { DEFAULT_SHARES, MAX_SHARE, MIN_SHARE, editShares, projectWorkloads, shownShare, validShares } from "./lineDeployment";

test.each(Object.values(DEFAULT_SHARES))("each unit can be edited without losing deployment time (%p)", (...shares) => {
  for (let index = 0; index < shares.length; index += 1) {
    for (let value = MIN_SHARE; value <= MAX_SHARE; value += 1) {
      const edited = editShares(shares, index, value);
      expect(edited[index]).toBe(value);
      expect(validShares(edited)).toBe(true);
    }
  }
});

test("repairs an old allocation and reads fractional legacy shares", () => {
  expect(shownShare({ toi_share: 0.45 }, 0, "defense")).toBe(45);
  expect(validShares([35, 22, 20])).toBe(false);
  expect(editShares([35, 22, 20], 2, 23)).toEqual([35, 42, 23]);
});

test("adds shared game-state workloads and gives unused PK3 time to PK2", () => {
  const even = { forwards: [], defense: [{ toi_share: 45, slots: { LD: "a", RD: "b" } }] };
  const units = {
    power_play: { strategy: { unit1_share: 0.7 }, lines: [{ slots: { C: "a" } }] },
    penalty_kill: { strategy: { unit1_share: 0.6, unit2_share: 0.4 }, lines: [
      { slots: { D1: "a" } }, { slots: { D1: "b" } }, { slots: { D1: "unavailable" } },
    ] },
  };
  const players = { a: { availability: { placeable: true } }, b: { availability: { placeable: true } } };
  expect(projectWorkloads(even, units, players)).toEqual({
    a: { EV: 22.5, PP: 3.5, PK: 3 },
    b: { EV: 22.5, PP: 0, PK: 2 },
  });
});

test("forward lines and pairs stay inside real bench limits", () => {
  const f = editShares([33, 28, 22, 17], 0, 60, "forwards");
  expect(f[0]).toBe(40);
  expect(validShares(f, "forwards")).toBe(true);
  expect(validShares([50, 30, 12, 8], "forwards")).toBe(false);
  const d = editShares([45, 33, 22], 0, 70, "defense");
  expect(d[0]).toBe(48);
  expect(validShares(d, "defense")).toBe(true);
});
