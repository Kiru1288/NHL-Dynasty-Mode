import React from "react";
import {render,screen} from "@testing-library/react";
import {legacyApi} from "./legacyApi";
import {Honors,Gallery} from "./LivingHall";

jest.mock("./legacyApi",()=>({legacyApi:{living:jest.fn()},seasonLabel:String}));

test("the same player can carry AHL and NHL honours across teams",async()=>{
  legacyApi.living.mockResolvedValue({projection:{probability:22},events:[],watch:[],honors:[
    {season:2026,title:"AHL All-Star Classic",team:"Belleville Senators"},
    {season:2027,title:"NHL All-Star Game",team:"OTT"},
    {season:2026,title:"Les Cunningham Award",team:"Belleville Senators"}]});
  render(<Honors pid="44"/>);
  await screen.findByText("AHL All-Star Classic");
  expect(screen.getByText("NHL All-Star Game")).toBeTruthy();
  expect(screen.getByText("Les Cunningham Award")).toBeTruthy();
});

test("the museum renders archived home and away uniforms",async()=>{
  legacyApi.living.mockResolvedValue({looks:[{version:1,identity:{name:"Test Club",uniforms:{home:{},away:{},alternate:null}}}],eras:[],captains:[],trophies:[],pucks:[]});
  render(<Gallery page="museum" tid="ABC"/>);
  await screen.findByText(/Test Club/);
});
