import React from "react";
import {render,screen,fireEvent,waitFor} from "@testing-library/react";
import {AssignmentDesk} from "./CapLedger";
import {gameConfirm} from "../components/common/gameConfirm";
import {moveRosterPlayer} from "../services/franchiseService";
jest.mock("../services/franchiseService",()=>({moveRosterPlayer:jest.fn()}));
jest.mock("../components/common/gameConfirm",()=>({gameConfirm:jest.fn()}));
jest.mock("../components/PlayerHeadshot",()=>()=>null);
jest.mock("../game/GameUIContext",()=>({useGameUI:jest.fn()}));

function desk(count){
  const nhl=Array.from({length:count},(_,i)=>({id:"n"+i,name:"P"+i,counts_active:true}));
  nhl.push({id:"ir",name:"IR",counts_active:false});
  const ahl=[{id:"reserve",name:"Reserve"}];
  render(<AssignmentDesk teamId="A" franchiseState={{roster_browser:{organizations:[{team_id:"A",nhl,ahl}]}}}/>);
}
test("IR does not block a 23rd active player",async()=>{
  desk(22);
  moveRosterPlayer.mockResolvedValue({ok:true,moved:"ahl_to_nhl"});
  fireEvent.click(screen.getByLabelText("Select Reserve"));
  fireEvent.click(screen.getByTitle("Call the checked AHL players up"));
  await screen.findByText(/Call up finished/i);
  expect(moveRosterPlayer).toHaveBeenCalledWith({player_id:"reserve",action:"call_up_ahl"});
});
test("an over-limit team can waive a player after confirmation",async()=>{
  desk(24);
  gameConfirm.mockResolvedValue(true);
  moveRosterPlayer.mockResolvedValueOnce({ok:false,requires_waivers:true}).mockResolvedValueOnce({ok:true,moved:"cleared_to_ahl"});
  fireEvent.click(screen.getByLabelText("Select P0"));
  fireEvent.click(screen.getByTitle("Send the checked NHL players to the AHL"));
  await waitFor(()=>expect(moveRosterPlayer).toHaveBeenCalledWith({player_id:"n0",action:"send_down_ahl",confirm_waivers:true}));
  expect(gameConfirm).toHaveBeenCalledTimes(1);
});
