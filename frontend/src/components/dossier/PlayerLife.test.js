import React from "react";
import { render, screen } from "@testing-library/react";
import PlayerLife from "./PlayerLife";
import { api } from "../../services/api";

jest.mock("../../services/api", () => ({ api: { get: jest.fn() } }));
jest.mock("../PlayerHeadshot", () => () => <i />);

const year = {
  now: { title: "Career year", tone: "good", gp: 60, g: 28, pts: 50, pace: 42, early: false, last: "Not likely to last.", rows: [{ key: "luck", label: "Shooting luck", word: "Running hot", tone: "good", parts: [["Scores on", "19%"], ["Usually", "11%"]] }] },
  past: [{ year: 2025, g: 30, pts: 55, why: ["he is playing for a contract"], after: "fell", after_text: "He got paid and took his foot off." }],
};

test("says why his season looks the way it does", async () => {
  api.get.mockResolvedValue({ data: { found: true, year, mood: { word: "Happy", tone: "good", why: [] }, want: "score a goal", fear: "", story: null, career: null } });
  render(<PlayerLife playerId="p" />);
  expect(await screen.findByText("Career year")).toBeTruthy();
  expect(screen.getByText("Running hot")).toBeTruthy();
  expect(screen.getByText(/42% above his rating/)).toBeTruthy();
  expect(screen.getByText("Fell off")).toBeTruthy();
  expect(screen.getByText("score a goal")).toBeTruthy();
  expect(screen.queryByText("Dreads")).toBeNull();
});

test("a man with nothing to tell, and an old server", async () => {
  api.get.mockResolvedValueOnce({ data: { found: false, year: null, mood: null, story: null, career: null } });
  const { unmount } = render(<PlayerLife playerId="p" />);
  expect(await screen.findByText("Nothing to tell yet.")).toBeTruthy();
  unmount();
  api.get.mockRejectedValueOnce({ response: { status: 404 } });
  render(<PlayerLife playerId="p" />);
  expect(await screen.findByText("Restart the game server to open this page.")).toBeTruthy();
});
