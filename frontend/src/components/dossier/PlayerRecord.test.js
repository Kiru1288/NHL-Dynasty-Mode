import React from "react";
import {render,screen,fireEvent} from "@testing-library/react";
import PlayerRecord,{deeperStats} from "./PlayerRecord";

test("team filter isolates rates and history stays visible",()=>{
  const games=["OTT","TOR"].map((team_id,i)=>({team_id,team_name:team_id,scope:"regular_season",g:i+1,pts:i+1,toi_sec:1200}));
  const record={special_teams:{},team_splits:[],trade_history:[{date:"Oct 3",from:"OTT",to:"TOR"}],morale_history:[],roster_history:[]};
  render(<PlayerRecord log={{record,games}}/>);
  fireEvent.change(screen.getByLabelText("Team split"),{target:{value:"TOR"}});
  expect(screen.getByText("Goals / 60").nextElementSibling.textContent).toBe("6.00");
  expect(screen.getByText(/OTT → TOR/)).toBeTruthy();
  expect(Object.fromEntries(deeperStats(games,false))["PP points / 60"]).toBe("—");
  expect(deeperStats(games,false).length).toBeGreaterThanOrEqual(15);
  expect(deeperStats([{toi_sec:3600,sv:29,sa:30}],true).length).toBeGreaterThanOrEqual(15);
});
