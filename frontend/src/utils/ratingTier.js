// One colour scale for every overall in the game: the same colour means the same rating everywhere.
// Matches the Draft Room board. Styles: ".ovt-*" in game.css.
const TIERS = [[94, "gold"], [90, "purple"], [86, "blue"], [82, "cyan"], [77, "green"], [72, "orange"], [0, "grey"]];

export function overallTierClass(value) {
  const n = Number(value);
  if (!Number.isFinite(n) || n <= 0) return "ovt-grey";
  return `ovt-${TIERS.find(([min]) => n >= min)[1]}`;
}
