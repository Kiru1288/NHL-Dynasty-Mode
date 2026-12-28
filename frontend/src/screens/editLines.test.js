import React from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { EvenStrengthLines, PowerPlay, setPowerPlayForwards } from "./editLines";
import { useGameUI } from "../game/GameUIContext";
import { getAhlLines, getFranchiseChemistry, getFranchiseSystems, getLinesHub, getSystemOption, previewFranchiseChemistry, saveFranchiseLines, setFranchiseSystem } from "../services/franchiseService";

jest.mock("../game/GameUIContext", () => ({ useGameUI: jest.fn() }));
jest.mock("../services/franchiseService", () => ({
  getAhlLines: jest.fn(),
  getFranchiseChemistry: jest.fn(),
  getLinesHub: jest.fn(),
  getFranchiseSystems: jest.fn(),
  getSystemOption: jest.fn(),
  setFranchiseSystem: jest.fn(),
  previewFranchiseChemistry: jest.fn(),
  saveFranchiseLines: jest.fn(),
}));
jest.mock("../services/api", () => ({
  getFranchiseSessionId: () => "test-session",
  readSessionLineupCache: () => null,
  writeSessionLineupCache: jest.fn(),
}));
jest.mock("../components/franchise/lines/TeamLinesViewer", () => () => null);
jest.mock("../components/PlayerHeadshot", () => () => <img alt="" />);

beforeEach(() => {
  jest.clearAllMocks();
  getFranchiseChemistry.mockResolvedValue(null);
  previewFranchiseChemistry.mockResolvedValue(null);
  getLinesHub.mockResolvedValue({ ok: true });
  saveFranchiseLines.mockResolvedValue({ ok: true });
});

test("swaps forwards by pointer drag, balances a slider edit, and reloads the saved plan", async () => {
  const roster = [];
  function unit(id, name, positions, toi_share) {
    return { id, name, toi_share, slots: Object.fromEntries(positions.map(([slot, position]) => {
      const pid = `${id}-${slot}`;
      roster.push({ id: pid, name: `Player ${pid}`, position, ovr: 80 });
      return [slot, pid];
    })) };
  }
  const lines = {
    forwards: [33, 28, 22, 17].map((share, i) => unit(`f${i + 1}`, `Line ${i + 1}`, [["LW", "LW"], ["C", "C"], ["RW", "RW"]], share)),
    defense: [45, 33, 22].map((share, i) => unit(`d${i + 1}`, `Pair ${i + 1}`, [["LD", "LD"], ["RD", "RD"]], share)),
    goalies: [unit("g1", "Goalies", [["Starter", "G"], ["Backup", "G"]])],
  };
  const franchiseState = { session_id: "test-session", roster, lines: { even_strength: { lines } } };
  useGameUI.mockReturnValue({ franchiseState, setScreen: jest.fn(), setFranchiseState: jest.fn() });
  const view = render(<EvenStrengthLines />);
  await act(async () => {});
  const slot = (key) => view.container.querySelector(`[data-slot-key="${key}"]`);
  expect(slot("forwards:f1:C")).toHaveAttribute("data-pid", "f1-C");
  const original = Object.getOwnPropertyDescriptor(document, "elementFromPoint");
  Object.defineProperty(document, "elementFromPoint", { configurable: true, value: () => slot("forwards:f2:C") });
  const pointer = (type, target, clientX) => fireEvent(target, new MouseEvent(type, { bubbles: true, cancelable: true, clientX }));
  try {
    pointer("pointerdown", slot("forwards:f1:C").querySelector("img"), 5);
    pointer("pointermove", window, 50);
    pointer("pointerup", window, 100);
  } finally {
    if (original) Object.defineProperty(document, "elementFromPoint", original);
    else delete document.elementFromPoint;
  }
  expect(slot("forwards:f1:C")).toHaveAttribute("data-pid", "f2-C");
  expect(slot("forwards:f2:C")).toHaveAttribute("data-pid", "f1-C");
  expect(document.querySelector(".lb-pointer-ghost")).toBeNull();
  fireEvent.change(screen.getByRole("slider", { name: "Line 1 even-strength share" }), { target: { value: "40" } });
  // The fourth line stops at its 12% floor; the rest comes off the third line.
  expect(screen.getByRole("slider", { name: "Line 4 even-strength share" })).toHaveValue("12");
  // Ice time lives on the line's own control; player cards no longer repeat it.
  expect(screen.getByRole("slider", { name: "Line 1 even-strength share" }).closest(".kl-min")).toHaveTextContent(/20(\.0)?\s*EV MIN/);
  expect(slot("forwards:f1:C")).not.toHaveTextContent(/min/);
  await act(async () => new Promise((resolve) => setTimeout(resolve, 0)));
  fireEvent.click(screen.getByRole("button", { name: "Save lines" }));
  await waitFor(() => expect(saveFranchiseLines).toHaveBeenCalledTimes(1));
  const saved = saveFranchiseLines.mock.calls[0][0].lines;
  expect(saved.forwards.map((line) => line.toi_share)).toEqual([40, 28, 20, 12]);
  await screen.findByRole("button", { name: /Saved/ });
  view.unmount();
  franchiseState.lines = { even_strength: { lines: saved } };
  const reloaded = render(<EvenStrengthLines />);
  await act(async () => {});
  expect(reloaded.container.querySelector('[data-slot-key="forwards:f1:C"]')).toHaveAttribute("data-pid", "f2-C");
  expect(screen.getByRole("slider", { name: "Line 1 even-strength share" })).toHaveValue("40");
});

test("PP formation repositions the rink slots and settings can be undone and saved", async () => {
  const unit = { id: "pp1", name: "Power Play 1", slots: { LW: "wing", C: "", RW: "", LD: "", RD: "" } };
  const franchiseState = { roster: [{ id: "wing", name: "Test Winger", position: "LW" }], lines: { power_play: { lines: [unit] } } };
  useGameUI.mockReturnValue({ franchiseState, setScreen: jest.fn(), setFranchiseState: jest.fn() });
  const view = render(<PowerPlay />);
  await act(async () => {});
  const left = view.container.querySelector('[data-slot-key="pp1:LW"]');
  const startingTop = left.style.top;
  fireEvent.click(screen.getByRole("button", { name: /1-3-1/ }));
  expect(left).toHaveTextContent("Left half-wall");
  expect(left.style.top).not.toBe(startingTop);
  fireEvent.click(screen.getByRole("button", { name: "Undo" }));
  expect(left.style.top).toBe(startingTop);
  fireEvent.click(screen.getByRole("button", { name: "Redo" }));
  fireEvent.click(screen.getByRole("button", { name: "Save units" }));
  await waitFor(() => expect(saveFranchiseLines).toHaveBeenCalledWith(expect.objectContaining({
    unit_type: "power_play",
    strategy: { setup: "one_three_one" },
  })));
});

test("AHL shows affiliate context and fixed deployment without fetching NHL results", async () => {
  getAhlLines.mockResolvedValue({
    team_name: "Belleville Senators",
    next_game: { date: "2026-12-04", home: false, opp_name: "Toronto Marlies" },
    roster: [{ id: "ahl-center", name: "Affiliate Center", position: "C" }],
    lines: { forwards: [{ id: "f1", slots: { C: "ahl-center" } }] },
    toi_by_line: { forwards: [18.5, 15.5, 12.5, 8.5], defense: [23, 19.5, 15.5] },
  });
  useGameUI.mockReturnValue({ franchiseState: { session_id: "test-session" }, setScreen: jest.fn() });
  render(<EvenStrengthLines ahl />);
  // The AHL screen opens on Player growth; the lines are the next tab.
  fireEvent.click(await screen.findByRole("button", { name: "AHL lines" }));
  expect(await screen.findByText(/Toronto Marlies/)).toBeInTheDocument();
  expect(screen.getByText("18.5 min")).toBeInTheDocument();
  expect(screen.queryByRole("slider")).toBeNull();
  expect(getLinesHub).not.toHaveBeenCalled();
});

function fullLineup() {
  const roster = [];
  function unit(id, name, positions, extra = {}) {
    return { id, name, ...extra, slots: Object.fromEntries(positions.map(([slot, position]) => {
      const pid = `${id}-${slot}`;
      roster.push({ id: pid, name: `Longname Player ${pid}`, position, ovr: 80 });
      return [slot, pid];
    })) };
  }
  const lines = {
    forwards: [33, 28, 22, 17].map((share, i) => unit(`f${i + 1}`, `Line ${i + 1}`, [["LW", "LW"], ["C", "C"], ["RW", "RW"]], { toi_share: share })),
    defense: [45, 33, 22].map((share, i) => unit(`d${i + 1}`, `Pair ${i + 1}`, [["LD", "LD"], ["RD", "RD"]], { toi_share: share })),
    goalies: [unit("g1", "Goalies", [["Starter", "G"], ["Backup", "G"]])],
  };
  return { roster, lines };
}

test("player pool shows each dressed player's assignment and the full name", async () => {
  const { roster, lines } = fullLineup();
  useGameUI.mockReturnValue({ franchiseState: { session_id: "test-session", roster, lines: { even_strength: { lines } } }, setScreen: jest.fn(), setFranchiseState: jest.fn() });
  render(<EvenStrengthLines />);
  await act(async () => {});
  expect(screen.getAllByText("Longname Player f2-C").length).toBeGreaterThan(0);
  expect(screen.getByText("Line 2 · C")).toBeInTheDocument();
  expect(screen.getByText("Pair 3 · RD")).toBeInTheDocument();
  expect(document.querySelector(".lb-where.is-in")).not.toBeNull();
  expect([...document.querySelectorAll(".lb-where")].map((el) => el.textContent)).toContain("Starter");
  // Energy is not repeated on every row when nobody is tired.
  expect(screen.queryByText(/Energy 100%/)).toBeNull();
});

test("goalie view shows the plan comparison without the strategy pages", async () => {
  const { roster, lines } = fullLineup();
  useGameUI.mockReturnValue({ franchiseState: { session_id: "test-session", roster, lines: { even_strength: { lines } } }, setScreen: jest.fn(), setFranchiseState: jest.fn() });
  const view = render(<EvenStrengthLines />);
  await act(async () => {});
  fireEvent.click(screen.getAllByRole("button", { name: "Goalies" })[0]);
  await act(async () => {});
  expect(view.container.querySelector(".stb")).toBeNull();
  expect(screen.getByText("How the coach splits the net")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: /Tandem/ }));
  fireEvent.click(screen.getByRole("button", { name: "Save lines" }));
  await waitFor(() => expect(saveFranchiseLines).toHaveBeenCalled());
  expect(saveFranchiseLines.mock.calls[0][0].goalie_plan).toEqual(expect.objectContaining({ usage: "tandem" }));
});

test("special teams show one active rink with unit tabs and the advisory wording reflects personnel", async () => {
  const units = [1, 2].map((n) => ({ id: `pp${n}`, name: `Power Play ${n}`, slots: { LW: `w${n}`, C: "", RW: "", LD: "", RD: "" } }));
  const roster = [{ id: "w1", name: "First Winger", position: "LW" }, { id: "w2", name: "Second Winger", position: "LW" }];
  useGameUI.mockReturnValue({ franchiseState: { roster, lines: { power_play: { lines: units } } }, setScreen: jest.fn(), setFranchiseState: jest.fn() });
  const view = render(<PowerPlay />);
  await act(async () => {});
  expect(view.container.querySelectorAll(".st-rink")).toHaveLength(1);
  expect(view.container.querySelector('[data-slot-key="pp1:LW"]')).not.toBeNull();
  fireEvent.click(screen.getByRole("tab", { name: /PP2/ }));
  expect(view.container.querySelectorAll(".st-rink")).toHaveLength(1);
  expect(view.container.querySelector('[data-slot-key="pp2:LW"]')).not.toBeNull();
  // A one-player unit is not told to "add a shooter": tips wait until the unit is mostly filled.
  expect(screen.queryByText(/Add a true shooter/)).toBeNull();
});

test("a healthy scratch cannot sit on the power play when no even-strength lines are saved", async () => {
  // 13 forwards and 7 D with nothing saved: the auto-built lineup dresses 12 F and 6 D,
  // so the weakest forward and D are scratched. A stale PP unit still lists the forward.
  const fwdPos = ["C", "LW", "RW"];
  const roster = [
    ...Array.from({ length: 12 }, (_, i) => ({ id: `f${i}`, name: `Forward ${i}`, position: fwdPos[i % 3], overall: 85 - i })),
    { id: "fx", name: "Scratched Forward", position: "LW", overall: 40 },
    ...Array.from({ length: 6 }, (_, i) => ({ id: `d${i}`, name: `Defence ${i}`, position: "D", overall: 84 - i })),
    { id: "dx", name: "Scratched Defence", position: "D", overall: 41 },
  ];
  const units = [
    { id: "pp1", name: "Power Play 1", slots: { LW: "fx", C: "f0", RW: "f2", LD: "d0", RD: "dx" } },
    { id: "pp2", name: "Power Play 2", slots: { LW: "f1", C: "f3", RW: "f5", LD: "d1", RD: "" } },
  ];
  useGameUI.mockReturnValue({ franchiseState: { roster, lines: { power_play: { lines: units } } }, setScreen: jest.fn(), setFranchiseState: jest.fn() });
  const view = render(<PowerPlay />);
  await act(async () => {});
  const slotText = (key) => view.container.querySelector(`[data-slot-key="${key}"]`)?.textContent || "";
  expect(slotText("pp1:LW")).not.toMatch(/Scratched Forward/);
  expect(slotText("pp1:RD")).not.toMatch(/Scratched Defence/);
  expect(slotText("pp1:C")).toMatch(/85/); // the dressed centre stays on the unit
  expect(view.container.textContent).not.toMatch(/Scratched Forward|Scratched Defence/);
});

test("strategy pages replace the lineup, use one set of job names and claim nothing before a game", async () => {
  const option = (key, label) => ({ key, label, blurb: `${label} blurb`, learned: 0, skills_f: ["Speed"], skills_d: ["Gap Control"] });
  const payload = (selected) => ({ ok: true, learn_max: 8, impact: {}, categories: [
    { key: "forecheck", label: "Forecheck", strength: "EV", selected, options: [option("trap", "1-3-1 Trap"), option("aggressive", "2-1-2 Aggressive")] },
    { key: "pp", label: "Power play", strength: "PP", selected: "spread", options: [option("spread", "1-2-2 Spread")] },
  ] });
  getFranchiseSystems.mockResolvedValue(payload("trap"));
  setFranchiseSystem.mockResolvedValue(payload("aggressive"));
  getSystemOption.mockResolvedValue({ ok: true, usage: { clubs: [] }, yours: [{ id: "x", name: "Skill Reader", pos: "C", ovr: 85, learned: 0, skills: [{ key: "spd", label: "Speed", rating: 88 }] }] });
  const { roster, lines } = fullLineup();
  useGameUI.mockReturnValue({ franchiseState: { session_id: "test-session", roster, lines: { even_strength: { lines } } }, setScreen: jest.fn(), setFranchiseState: jest.fn() });
  const view = render(<EvenStrengthLines />);
  await act(async () => {});
  expect(screen.getAllByRole("button", { name: "Systems" })).toHaveLength(1);

  fireEvent.click(screen.getByRole("button", { name: "Systems" }));
  await screen.findByText("Skill Reader");
  expect(view.container.querySelector(".lb-workspace")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Use this" }));
  await waitFor(() => expect(setFranchiseSystem).toHaveBeenCalledWith("forecheck", "aggressive"));

  fireEvent.click(screen.getByRole("button", { name: "Deployment" }));
  expect(screen.getByRole("combobox", { name: "Line 4 job" })).toHaveDisplayValue("Checking");
  fireEvent.change(screen.getByRole("combobox", { name: "Line 4 job" }), { target: { value: "energy" } });
  expect(screen.getByRole("combobox", { name: "Line 4 job" })).toHaveDisplayValue("Energy");

  fireEvent.click(screen.getByRole("button", { name: "Performance" }));
  expect(screen.getByText("No games yet")).toBeInTheDocument();
  expect(screen.queryByText(/staff would change/)).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Even strength" }));
  expect(view.container.querySelector(".lb-workspace")).not.toBeNull();
});

function powerPlayClub() {
  const { roster, lines } = fullLineup();
  const slots = (LW, C, RW, LD, RD) => ({ LW, C, RW, LD, RD });
  const units = [
    { id: "pp1", name: "Power Play 1", slots: slots("f1-LW", "f1-C", "f1-RW", "d1-LD", "d1-RD") },
    { id: "pp2", name: "Power Play 2", slots: slots("f2-LW", "f2-C", "f2-RW", "f3-C", "d2-LD") },
  ];
  return { roster, units, state: { session_id: "test-session", roster, lines: { even_strength: { lines }, power_play: { lines: units } } } };
}

test("a power play can use four or five forwards and saves them", async () => {
  const { state } = powerPlayClub();
  useGameUI.mockReturnValue({ franchiseState: state, setScreen: jest.fn(), setFranchiseState: jest.fn() });
  render(<PowerPlay />);
  await act(async () => {});
  const forwards = () => Object.values(saveFranchiseLines.mock.calls.at(-1)[0].lines.find((line) => line.id === "pp1").slots).filter((id) => id.startsWith("f"));
  for (const [button, count] of [["4 forwards, 1 D", 4], ["5 forwards", 5], ["3 forwards, 2 D", 3]]) {
    fireEvent.click(screen.getByRole("button", { name: button }));
    expect(screen.getByRole("button", { name: button })).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(await screen.findByRole("button", { name: "Save units" }));
    await waitFor(() => expect(forwards()).toHaveLength(count));
    const saved = saveFranchiseLines.mock.calls.at(-1)[0].lines.flatMap((line) => Object.values(line.slots)).filter(Boolean);
    expect(new Set(saved).size).toBe(saved.length);
    await screen.findByRole("button", { name: /Saved/ });
  }
});

test("a forward from PP2 can be dragged onto a PP1 point spot", async () => {
  const { state } = powerPlayClub();
  useGameUI.mockReturnValue({ franchiseState: state, setScreen: jest.fn(), setFranchiseState: jest.fn() });
  const view = render(<PowerPlay />);
  await act(async () => {});
  const pool = [...view.container.querySelectorAll(".lb-player")].find((row) => row.textContent.includes("f2-C"));
  const target = () => view.container.querySelector('[data-slot-key="pp1:RD"]');
  const original = Object.getOwnPropertyDescriptor(document, "elementFromPoint");
  Object.defineProperty(document, "elementFromPoint", { configurable: true, value: target });
  const pointer = (type, node, clientX) => fireEvent(node, new MouseEvent(type, { bubbles: true, cancelable: true, clientX }));
  try {
    pointer("pointerdown", pool, 5);
    pointer("pointermove", window, 50);
    pointer("pointerup", window, 100);
  } finally {
    if (original) Object.defineProperty(document, "elementFromPoint", original);
    else delete document.elementFromPoint;
  }
  expect(target()).toHaveAttribute("data-pid", "f2-C");
});

test("the forward count stays put when no spare forward is dressed", () => {
  const { roster, units } = powerPlayClub();
  const onUnits = units.flatMap((unit) => Object.values(unit.slots));
  expect(setPowerPlayForwards(units, "pp1", 5, roster, new Set(onUnits))).toBeNull();
});
