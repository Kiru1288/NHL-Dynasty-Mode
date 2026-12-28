import React from "react";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { requestNtcWaive } from "../services/franchiseService";
import TradeClauseMeeting, { useTradeMeetings } from "./TradeClauseMeeting";

jest.mock("../services/franchiseService", () => ({ requestNtcWaive: jest.fn() }));
jest.mock("../components/PlayerHeadshot", () => () => null);

beforeEach(() => {
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  HTMLDialogElement.prototype.close = function () { this.open = false; };
  requestNtcWaive.mockReset().mockImplementation(async p => ({
    decision: p.preview ? { accepted:false, can_request:true } :
      p.source_team_id === "A" ? { accepted:true } :
        { accepted:false, reason:"Staying here", reask_after_label:"Nov 5" }
  }));
});

function Desk({partner="B"}) {
  const left = [null, {id:"1", name:"Jones", protection:"NMC"}];
  const right = [{id:"2", name:"Lee", protection:"NTC"}, {id:"p", type:"pick", year:2027, round:2}];
  const meeting = useTradeMeetings(left, right, "A", partner, 10);
  return <>
    <button onClick={()=>meeting.open(meeting.pending[0]?.key)}>Meet {meeting.pending.length}</button>
    {meeting.current && <TradeClauseMeeting key={meeting.current.key} meeting={meeting}
      left={left.filter(Boolean)} right={right} userTeam={{id:"A",name:"Home"}} partnerTeam={{id:partner,name:partner}} />}
  </>;
}
const click = text => fireEvent.click(screen.getByText(text));

test("draft stays intact and asks only on explicit confirmation for each direction", async () => {
  render(<Desk />);
  click("Meet 2");
  await screen.findByText("Ask to waive");
  click("Back to trade");
  expect(requestNtcWaive.mock.calls.every(([p])=>p.preview)).toBe(true);
  click("Meet 2");
  click("Ask to waive");
  await screen.findByText("Consent granted");
  expect(requestNtcWaive).toHaveBeenLastCalledWith({player_id:"1",source_team_id:"A",destination_team_id:"B"});
  click("Meet next player");
  click("Request permission via GM");
  await screen.findByText("Consent declined");
  expect(requestNtcWaive).toHaveBeenLastCalledWith({player_id:"2",source_team_id:"B",destination_team_id:"A"});
  expect(screen.getByText(/Nov 5/)).toBeTruthy();
  click("Back to trade");
  click("Meet 1");
  expect(screen.queryByText("Request permission via GM")).toBeNull();
  expect(screen.getByText("Jones")).toBeTruthy();
});

test("a different destination must be checked again", async () => {
  requestNtcWaive.mockResolvedValueOnce({decision:{accepted:true, waived:false}});
  const view = render(<Desk />);
  await screen.findByText("Meet 1");
  view.rerender(<Desk partner="C"/>);
  await waitFor(()=>expect(requestNtcWaive).toHaveBeenCalledWith({
    player_id:"1",source_team_id:"A",destination_team_id:"C",preview:true
  }));
  click("Meet 2");
  await screen.findByText("Ask to waive");
  expect(screen.getByText(/Proposed destination.*C/)).toBeTruthy();
});
