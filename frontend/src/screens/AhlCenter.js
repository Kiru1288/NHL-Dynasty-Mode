import React from "react";
import { EvenStrengthLines, LinesScope } from "./editLines";

/** AHL affiliate lines, with chemistry, fit, captains and prospect development.
 *  AHL stats live in Stats Central (NHL / AHL switch). */
export default function AhlCenter(props) {
  return (
    <LinesScope level="ahl">
      <EvenStrengthLines {...(props || {})} ahl />
    </LinesScope>
  );
}
