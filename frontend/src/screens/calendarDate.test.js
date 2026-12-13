import { isFutureIso, isPastIso, selectionOutsideViewedMonth, simTargetLabel } from "./calendarDate";

test("a future calendar day can be a simulation target", () => {
  expect(isFutureIso("2026-11-25", "2026-09-15")).toBe(true);
  expect(simTargetLabel("2026-11-25", "2026-09-15")).toBe("Sim to Nov 25");
});

test("today and past days are not simulation targets", () => {
  expect(isFutureIso("2026-09-15", "2026-09-15")).toBe(false);
  expect(isPastIso("2026-09-14", "2026-09-15")).toBe(true);
  expect(simTargetLabel("2026-09-15", "2026-09-15")).toBe("Pick a future date");
});

test("browsing November does not treat a September selection as inside the month", () => {
  expect(selectionOutsideViewedMonth("2026-09-15", 2026, 10)).toBe(true);
  expect(selectionOutsideViewedMonth("2026-11-25", 2026, 10)).toBe(false);
});

test("year boundaries and leap day stay on the written calendar date", () => {
  expect(selectionOutsideViewedMonth("2027-01-02", 2026, 11)).toBe(true);
  expect(selectionOutsideViewedMonth("2028-02-29", 2028, 1)).toBe(false);
  expect(isFutureIso("2027-01-01", "2026-12-31")).toBe(true);
});
