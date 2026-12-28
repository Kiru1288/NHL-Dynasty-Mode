import {act,renderHook,waitFor} from "@testing-library/react";
import {api} from "../services/api";
import useAiBooth from "./useAiBooth";

jest.mock("../services/api",()=>({api:{post:jest.fn()}}));

test("only displayed plays go to the optional receive-only booth",async()=>{
  const dc={readyState:"open",send:jest.fn(),close:jest.fn()};
  const pc={createDataChannel:()=>dc,addTransceiver:jest.fn(),createOffer:async()=>({sdp:"offer"}),
    setRemoteDescription:jest.fn(),setLocalDescription:jest.fn(),close:jest.fn()};
  const old=window.RTCPeerConnection;
  window.RTCPeerConnection=jest.fn(()=>pc);
  const pause=jest.spyOn(window.HTMLMediaElement.prototype,"pause").mockImplementation(()=>{});
  api.post.mockResolvedValue({data:{sdp:"answer"}});
  const base={enabled:false,events:[{seq:1,type:"goal"}],teams:{away:{abbr:"OTT"},home:{abbr:"UTA"}},
    sessionId:"local",score:{home:0,away:1},lang:"en",speed:1,volume:.5};
  const {rerender,unmount}=renderHook(props=>useAiBooth(props),{initialProps:base});
  expect(api.post).not.toHaveBeenCalled();
  rerender({...base,enabled:true});
  await waitFor(()=>expect(pc.setRemoteDescription).toHaveBeenCalledWith({type:"answer",sdp:"answer"}));
  expect(pc.addTransceiver).toHaveBeenCalledWith("audio",{direction:"recvonly"});
  act(()=>dc.onopen());
  expect(dc.send).not.toHaveBeenCalled();
  const goal={type:"goal",seq:2,shooter_name:"Test scorer",private:"excluded"};
  rerender({...base,enabled:true,events:[goal]});
  expect(dc.send).toHaveBeenCalledTimes(1);
  const sent=dc.send.mock.calls[0][0];
  expect(sent).toContain("Test scorer");
  expect(sent).not.toContain("excluded");
  expect(JSON.parse(sent).response.output_modalities).toEqual(["audio"]);
  rerender({...base,enabled:true,paused:true,events:[goal]});
  expect(dc.send).toHaveBeenCalledWith(JSON.stringify({type:"output_audio_buffer.clear"}));
  unmount();
  expect(pc.close).toHaveBeenCalledTimes(1);
  pause.mockRestore();
  window.RTCPeerConnection=old;
});
