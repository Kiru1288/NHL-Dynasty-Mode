/** Date-only helpers for the franchise calendar. ISO strings compare as calendar dates. */

export function isFutureIso(selectedIso, todayIso) {
  return Boolean(selectedIso && todayIso && selectedIso > todayIso);
}

export function isPastIso(selectedIso, todayIso) {
  return Boolean(selectedIso && todayIso && selectedIso < todayIso);
}

export function selectionOutsideViewedMonth(selectedIso, viewYear, viewMonthIndex) {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(String(selectedIso || ""))) return false;
  const year = Number(selectedIso.slice(0, 4));
  const month = Number(selectedIso.slice(5, 7)) - 1;
  return year !== viewYear || month !== viewMonthIndex;
}

export function simTargetLabel(selectedIso, todayIso) {
  if (!isFutureIso(selectedIso, todayIso)) return "Pick a future date";
  const [, month, day] = selectedIso.split("-");
  const names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  return `Sim to ${names[Number(month) - 1]} ${Number(day)}`;
}
