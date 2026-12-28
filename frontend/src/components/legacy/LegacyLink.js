import React from "react";
import {useGameUI} from "../../game/GameUIContext";
import {SCREENS} from "../../game/constants";
import {setLegacyFocus} from "./legacyApi";
import "./living.css";

export default function LegacyLink({page,children,className="legacy-link"}) {
  const {setScreen}=useGameUI();
  return <button type="button" className={className} onClick={()=>{
    setLegacyFocus({section:page});
    setScreen(SCREENS.LEGACY_HALL);
  }}>{children}</button>;
}
