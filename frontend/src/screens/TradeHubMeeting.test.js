import React from "react";
import {render, screen, fireEvent, waitFor} from "@testing-library/react";
import TradeHub from "./TradeHub";
import {useGameUI} from "../game/GameUIContext";
import {requestNtcWaive, submitTradePackage} from "../services/franchiseService";

jest.mock("../game/GameUIContext",()=>({useGameUI:jest.fn()}));
jest.mock("../components/PlayerHeadshot",()=>()=>null);
jest.mock("../components/legacy/LegacyLink",()=>()=>null);
jest.mock("./RosterScreen",()=>({normalizeRosterBrowserPlayer:p=>p}));
jest.mock("../services/franchiseService",()=>({
  requestNtcWaive:jest.fn(), submitTradePackage:jest.fn(), peekTradeAssets:()=>({}),
  getTradeAssetIntel:async()=>null, getTradeTalk:async()=>null, getInboundTradeOffers:async()=>({}), evaluateTradePackage:async()=>({})
}));

test("Meetings opens a draft with the player and consent restores Propose",async()=>{
  HTMLDialogElement.prototype.showModal=function(){this.open=true;};
  HTMLDialogElement.prototype.close=function(){this.open=false;};
  const org=(team_id,name,clause_label)=>({team_id,name:team_id,
    nhl:[{id:name,player_id:name,name,position:"C",ovr:80,contract:{},clause_label}]});
  const franchiseState={user_team_id:"OTT",roster_browser:{organizations:[
    org("OTT","Jones","NMC"),org("TOR","Smith","None")]}};
  useGameUI.mockImplementation(()=>{
    const [pendingTradeSeed,setPendingTradeSeed]=React.useState({waiverPlayerId:"Jones"});
    return {franchiseState,pendingTradeSeed,setPendingTradeSeed};
  });
  requestNtcWaive.mockImplementation(async p=>({decision:{accepted:!p.preview,can_request:!!p.preview}}));
  const {container}=render(<TradeHub/>);
  await waitFor(()=>expect(requestNtcWaive).toHaveBeenCalledWith({
    player_id:"Jones",source_team_id:"OTT",destination_team_id:"TOR",preview:true
  }));
  const target=Array.from(container.querySelectorAll(".kd-row")).find(row=>row.textContent.includes("Smith"));
  fireEvent.click(target);
  fireEvent.click(await screen.findByText(/Meet · Jones/));
  fireEvent.click(await screen.findByText("Ask to waive"));
  await screen.findByText("Consent granted");
  fireEvent.click(screen.getByText("Back to trade"));
  const button=container.querySelector(".kd-propose .trade-hub-propose-btn");
  expect(button.textContent).toMatch(/propose/i);
  expect(button.disabled).toBe(false);
  expect(submitTradePackage).not.toHaveBeenCalled();
});
