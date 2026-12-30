import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import EntryDraftMenu from "./EntryDraftMenu";

jest.mock("../../game/GameUIContext", () => ({
  useGameUI: () => ({ mergeFranchiseState: jest.fn() }),
}));

jest.mock("../../services/franchiseService", () => ({
  acceptEntryDraftTrade: jest.fn(),
  completeEntryDraft: jest.fn(),
  getDraftProspectProfile: jest.fn(() => Promise.resolve(null)),
  getEntryDraftState: jest.fn(),
  simEntryDraftToUserPick: jest.fn(),
  startEntryDraft: jest.fn(),
  submitCpuDraftPick: jest.fn(),
  submitDraftPick: jest.fn(),
}));

function userPick(overrides) {
  return {
    team_id: "OTT",
    team_name: "Ottawa Senators",
    position: "C",
    round: 1,
    development_path: "NCAA",
    scouting_confidence: 72,
    drafted_overall: 80,
    drafted_potential: 88,
    current_ovr_range: [74, 81],
    ...overrides,
  };
}

function franchise(draft) {
  return {
    user_team_id: "OTT",
    season_year: 2026,
    draft,
  };
}

const completedDraft = {
  draft_completed: true,
  draft_started: true,
  draft_year: 2027,
  draft_order: [
    { team_id: "OTT", team_name: "Ottawa Senators" },
    { team_id: "TOR", team_name: "Toronto Maple Leafs" },
  ],
  completed_picks: [
    userPick({
      prospect_id: "reach",
      prospect_name: "Ada Reach",
      overall_pick: 5,
      final_rank: 19,
      public_rank_at_pick: 19,
      public_rank_delta: -14,
      scouting_confidence: 30,
    }),
    userPick({
      prospect_id: "value",
      prospect_name: "Bea Value",
      position: "D",
      overall_pick: 40,
      round: 2,
      final_rank: 24,
      public_rank_at_pick: 24,
      public_rank_delta: 16,
      development_path: "Junior",
    }),
    userPick({
      prospect_id: "expected",
      prospect_name: "Cal Expected",
      overall_pick: 70,
      round: 3,
      final_rank: 62,
      public_rank_at_pick: 62,
      public_rank_delta: 8,
      development_path: "Europe",
    }),
    userPick({
      prospect_id: "edge-value",
      prospect_name: "Dee Edge",
      overall_pick: 12,
      final_rank: 2,
      public_rank_delta: 10,
    }),
    userPick({
      prospect_id: "edge-expected",
      prospect_name: "Eli Near",
      overall_pick: 13,
      final_rank: 4,
      public_rank_delta: 9,
    }),
  ],
  recap: {
    user_grade: "B+",
    user_grade_score: 80,
    user_class_rank: "9th of 32",
    user_pick_count: 5,
    grade_headline: "A good class: you got value.",
    grade_breakdown: [
      { key: "talent", label: "Talent", weight: 40, value: 82, letter: "B+", note: "Led by Ada Reach at 5." },
      { key: "value", label: "Value", weight: 35, value: 60, letter: "C", note: "Ada Reach was ranked 19." },
    ],
    team_grades: [
      { team_id: "TOR", team_name: "Toronto Maple Leafs", letter: "A", score: 88, rank: 1, parts: [], picks: 1 },
      { team_id: "OTT", team_name: "Ottawa Senators", letter: "B+", score: 80, rank: 9, parts: [], picks: 5 },
    ],
    pick_grades: { reach: { letter: "D", score: 55, why: "Ranked 19, so he went 14 spots early." }, value: { letter: "A", score: 88, why: "Ranked 24, so he fell 16 spots." } },
    instead: { reach: [{ prospect_id: "steal-1", name: "League Steal", position: "C", overall: 80, potential: 95, rank: 4, taken: 20, team_id: "TOR", team_name: "Toronto Maple Leafs", score: 90, letter: "A", change: 10 }] },
    best_steals: [],
    biggest_reaches: [],
    headlines: [],
    still_on_board: [],
  },
};

describe("draft recap", () => {
  test("shows the grade, why, and what another pick would have changed", async () => {
    render(<EntryDraftMenu franchiseState={franchise(completedDraft)} onContinue={jest.fn()} onBack={jest.fn()} />);
    expect(screen.getByLabelText("Draft grade B+")).toBeInTheDocument();
    expect(screen.getByText("A good class: you got value.")).toBeInTheDocument();
    expect(screen.getByText("Led by Ada Reach at 5.")).toBeInTheDocument();
    expect(screen.getByText("Ranked 19, so he went 14 spots early.")).toBeInTheDocument();
    await userEvent.click(screen.getByText("League Steal"));
    expect(screen.getByText("He would have been worth 10 more points.")).toBeInTheDocument();
    await userEvent.click(screen.getByText("Bea Value"));
    expect(screen.getByText("Ranked 24, so he fell 16 spots.")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("tab", { name: "All 32 clubs" }));
    expect(screen.getAllByText("Toronto Maple Leafs").length).toBeGreaterThan(0);
  });

  test("says so when the user made no picks", () => {
    render(<EntryDraftMenu franchiseState={franchise({ draft_completed: true, draft_started: true, draft_year: 2027, completed_picks: [], draft_order: [], recap: { user_pick_count: 0 } })} onContinue={jest.fn()} onBack={jest.fn()} />);
    expect(screen.getByText("You did not make a pick this year")).toBeInTheDocument();
  });
});
