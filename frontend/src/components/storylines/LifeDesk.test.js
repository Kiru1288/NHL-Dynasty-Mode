import React from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import LifeDesk from "./LifeDesk";
import CareerStories from "../legacy/CareerStories";
import { api } from "../../services/api";

jest.mock("../../services/api", () => ({ api: { get: jest.fn() } }));
jest.mock("../PlayerHeadshot", () => () => <i />);

const story = {
  id: "1", event_id: "life_1_turn", player_id: "p", name: "Bo Ek", team_id: "1", team: "OTT", title: "The new shot", stage: "turn", good: false, grade: null, choice: "",
  chapters: [{ chapter: "start", head: "Ek throws out every stick", text: "All of them." }, { chapter: "turn", head: "Ek keeps missing", text: "High and wide.", note: "He is young.", effect: "Overall -1 for 8 games" }],
  choices: [{ id: "support", label: "Bring in a coach" }], days_left: 4,
};
const payload = {
  yours: [story], league: [], finished: [], league_finished: [], wishes: [{ name: "Bo Ek", kind: "want", text: "score a goal" }],
  people: [{ player_id: "p", name: "Bo Ek", pos: "F", age: 22, overall: 80, mood: "Down", tone: "bad", morale: 40, why: ["The losing"], want: "score a goal", fear: "" }],
};

test("shows the story and sends the choice", async () => {
  api.get.mockResolvedValue({ data: payload });
  const pick = jest.fn().mockResolvedValue({});
  render(<LifeDesk onChoose={pick} onOpenPlayer={() => {}} />);
  fireEvent.click(await screen.findByText("Bring in a coach"));
  await waitFor(() => expect(pick).toHaveBeenCalledWith("life_1_turn", "support"));
  expect(screen.getByText("Overall -1 for 8 games")).toBeTruthy();
  expect(screen.getByText("Nothing much")).toBeTruthy();
});

test("says so when the server is too old", async () => {
  api.get.mockRejectedValue({ response: { status: 404 } });
  render(<LifeDesk onChoose={() => {}} onOpenPlayer={() => {}} />);
  expect(await screen.findByText("Restart the game server to open this page.")).toBeTruthy();
});

test("a career opens on the chapter that defined it", () => {
  const c = (title, grade, iso) => ({ season: 2026, iso, key: title, title, grade, start: "s", turn: "t", ending: title + " ends", ending_text: "x", effect: "Overall 80 to 82 for good", from: 80, to: 82, team: "OTT", team_id: "1", age: 22 });
  const big = c("Big", 4, "2027-01-01");
  const row = { player_id: "p", name: "Bo Ek", pos: "F", team: "OTT", team_id: "1", title: "The making of him", line: "One story.", facts: [], defining: big, chapters: [big, c("Small", 3, "2027-03-01")] };
  render(<CareerStories d={{ ours: [row], league: [] }} open={() => {}} />);
  expect(screen.getByText("Big ends")).toBeTruthy();
  expect(screen.queryByText("Small ends")).toBeNull();
  fireEvent.click(screen.getByText("1 more chapter of his life"));
  expect(screen.getByText("Small ends")).toBeTruthy();
});
