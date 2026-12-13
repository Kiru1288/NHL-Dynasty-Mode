import React from "react";
import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { useGameUI } from "../game/GameUIContext";
import { SCREENS } from "../game/constants";
import { getLeagueOperations, getGovernance } from "../services/franchiseService";
import LeagueOperations from "./LeagueOperations";

jest.mock("../game/GameUIContext");
jest.mock("../services/api", () => ({ getFranchiseSessionId: () => "league-ops-test" }));
jest.mock("../services/franchiseService");
jest.mock("../utils/teamLogos", () => ({ resolveFranchiseTeamLogo: () => null }));

const teams = [
  { id: "1", name: "Montreal", rank: 1, market_tier: "Large", profit: 0, revenue: 205, relocation_risk: 0.33,
    relocation_risk_label: "Low", revenue_yoy_delta: 0, revenue_prior_m: 205 },
  { id: "2", name: "Ottawa", rank: 2, market_tier: "Small", profit: -0.5, revenue: 153, relocation_risk: 0.55, relocation_risk_label: "Med", losing_money: true },
];
const payload = {
  teams, teams_count: 2, losing_teams_count: 1, league_revenue: 358,
  league_average_revenue: 179, league_profit: -0.5, season: "2029–2030",
  relocation: { review_threshold: 0.55 },
  cba: {
    start_year: 2026, expiry_date: "2030-09-15", current_agreement: "CBA 2026–2030", display_only: true,
    pressure_level: "Med",
    potential_changes: [
      { name: "Escrow cut", owner_support: 57, player_support: 58 },
      { name: "Contract limits", owner_support: 48, player_support: 67 },
    ],
  },
};

const tab = (name) => fireEvent.click(within(screen.getByRole("navigation")).getByRole("button", { name }));
let back;
beforeEach(() => {
  jest.resetAllMocks();
  back = jest.fn();
  useGameUI.mockReturnValue({ franchiseState: { user_team_id: "1", stats_revision: 1 }, setScreen: back });
  getLeagueOperations.mockResolvedValue({ league_operations: payload });
  getGovernance.mockResolvedValue({ governance: { rulebook: [{ rule_id: "a", title: "Longer overtime", season: 2029 }], history: [] } });
});

test("reconciles the market filter with the overview and keeps missing history distinct", async () => {
  render(<LeagueOperations />);
  await screen.findByRole("heading", { name: "League financial outlook" });
  expect(screen.getByText("1 of 2")).toBeInTheDocument();
  tab("Markets");
  expect(screen.getByText("1 of 2 clubs losing money")).toBeInTheDocument();
  expect(within(screen.getByRole("table")).getByText("Flat")).toBeInTheDocument();
  expect(within(screen.getByRole("table")).getByText("No prior season")).toBeInTheDocument();
  fireEvent.change(screen.getByRole("combobox", { name: "Show" }), { target: { value: "Losing money" } });
  const table = screen.getByRole("table");
  expect(within(table).queryByRole("button", { name: "Montreal" })).toBeNull();
  expect(within(table).getByRole("button", { name: "Ottawa" })).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Open relocation case" }));
  expect(screen.getByRole("heading", { name: "Ottawa" })).toBeInTheDocument();
  expect(screen.getByText("Met")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Open market file" }));
  expect(screen.getByRole("heading", { name: "Ottawa" })).toBeInTheDocument();
});

test("shows read-only bargaining and loads Board records once across tab switches", async () => {
  render(<LeagueOperations />);
  await screen.findByRole("heading", { name: "League financial outlook" });
  tab("CBA");
  expect(screen.getByText("Read-only scenarios")).toBeInTheDocument();
  expect(screen.getByText("September 15, 2030")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Contract limits" }));
  expect(screen.getByRole("heading", { name: "Contract limits" })).toBeInTheDocument();
  tab("Board & Values");
  await screen.findByText("Longer overtime");
  tab("CBA");
  expect(screen.getByRole("heading", { name: "Contract limits" })).toBeInTheDocument();
  tab("Board & Values");
  expect(getGovernance).toHaveBeenCalledTimes(1);
  fireEvent.keyDown(window, { key: "Escape" });
  expect(back).toHaveBeenCalledWith(SCREENS.HUB);
});

test("ignores old responses when the franchise date changes and retries a failed fetch", async () => {
  let stale;
  getLeagueOperations.mockImplementationOnce(() => new Promise((resolve) => { stale = resolve; }));
  const { rerender } = render(<LeagueOperations />);
  const originalSignal = getLeagueOperations.mock.calls[0][0].signal;
  useGameUI.mockReturnValue({ franchiseState: { user_team_id: "1", stats_revision: 2 }, setScreen: back });
  getLeagueOperations.mockRejectedValueOnce(new Error("Unavailable"));
  rerender(<LeagueOperations />);
  await screen.findByRole("button", { name: "Try again" });
  expect(originalSignal.aborted).toBe(true);
  fireEvent.click(screen.getByRole("button", { name: "Try again" }));
  await screen.findByRole("heading", { name: "League financial outlook" });
  await act(async () => { stale({ league_operations: { ...payload, season: "2040–2041" } }); });
  expect(screen.queryByText("2040–2041")).toBeNull();
});
