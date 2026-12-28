/** Every goal of a game with what it meant when it went in. Oldest first. */
export function readGoals(events, teams = {}, final = false) {
  const score = { away: 0, home: 0 };
  const night = {};
  const goals = (events || []).filter((e) => e.type === "goal").map((e) => {
    const side = e.side === "home" ? "home" : "away";
    const other = side === "home" ? "away" : "home";
    score[side] += 1;
    if (Number.isFinite(e.score_after?.home) && Number.isFinite(e.score_after?.away)) {
      score.home = e.score_after.home;
      score.away = e.score_after.away;
    }
    const [mine, theirs] = [score[side], score[other]];
    const club = teams[side]?.abbr || "They";
    const who = e.shooter_id || e.shooter_name;
    if (who) night[who] = (night[who] || 0) + 1;
    const lead = mine - theirs;
    const meaning = e.period === 4 ? `${club} win it in overtime`
      : mine === 1 && theirs === 0 ? `${club} open the scoring`
        : lead === 0 ? `${club} tie it ${mine}-${theirs}`
          : lead === 1 ? `${club} take a ${mine}-${theirs} lead`
            : lead > 1 ? `${club} go up by ${lead}`
              : `${club} cut it to ${-lead}`;
    const tags = [];
    if (/^PP/i.test(e.strength || "")) tags.push("Power play");
    if (/^SH/i.test(e.strength || "")) tags.push("Short-handed");
    if (e.empty_net) tags.push("Empty net");
    return { ...e, side, meaning, tags, night: who ? night[who] : 1, after: { ...score }, big: lead === 0 || lead === 1 };
  });
  if (final && goals.length && score.home !== score.away) {
    const win = score.home > score.away ? "home" : "away";
    const need = Math.min(score.home, score.away) + 1;
    const winner = goals.filter((g) => g.side === win)[need - 1];
    if (winner) winner.tags = ["Game winner", ...winner.tags];
  }
  return goals;
}

/**
 * Who has scored, tonight and this season, for one club: tonight's scorers first, then its best goal scorers this season.
 * The roster's season totals were read when the game opened, so only goals after that point are added.
 */
export function scorerBoard(goals, roster = {}, side = "home", openedAt = 0, size = 7) {
  const tonight = {};
  const later = {};
  for (const g of goals) {
    if (g.side !== side || !g.shooter_id) continue;
    tonight[g.shooter_id] = (tonight[g.shooter_id] || 0) + 1;
    if (g.seq > (openedAt || 0)) later[g.shooter_id] = (later[g.shooter_id] || 0) + 1;
  }
  return Object.entries(roster || {})
    .filter(([, p]) => p.side === side && p.pos !== "G")
    .map(([id, p]) => ({ id, name: p.name, number: p.number, pos: p.pos, tonight: tonight[id] || 0, season: Number(p.season_goals || 0) + (later[id] || 0) }))
    .sort((a, b) => b.tonight - a.tonight || b.season - a.season || String(a.name).localeCompare(String(b.name)))
    .slice(0, size);
}
