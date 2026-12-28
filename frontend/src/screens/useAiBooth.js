import { useEffect, useRef, useState } from "react";
import { api } from "../services/api";

const priority = {final:6,goal:5,shootout_attempt:4,penalty:3,period_end:3,period_start:2,attempt:1,hit:1};
export function broadcastFacts(play, teams, score) {
  return {event:play.type, period:play.period, clock:play.clock, team:play.team_abbr,
    home:teams.home?.abbr, away:teams.away?.abbr, score:play.score_after || score,
    shooter:play.shooter_name, goalie:play.goalie_name, assists:play.assist_names,
    outcome:play.outcome, strength:play.strength, milestone:play.meta?.legacy,
    penalty:play.type==="penalty"?play.description:undefined, emptyNet:play.empty_net};
}

// Read only events released by the presentation clock. Never consume server look-ahead.
export default function useAiBooth({enabled,sessionId,events,teams,score,volume,lang,paused,speed}) {
  const [status,setStatus]=useState("");
  const [speaking,setSpeaking]=useState(false);
  const [caption,setCaption]=useState(null);
  const channel=useRef(null);
  const audio=useRef(null);
  const last=useRef(0);
  const busy=useRef(false);
  const lastCall=useRef(0);
  const latest=events[events.length-1]?.seq || 0;
  const ready=status==="AI on air";
  useEffect(()=>{
    setCaption(null);
    setSpeaking(false);
    busy.current=false;
    if(!enabled) { setStatus(""); return; }
    if(!window.RTCPeerConnection){setStatus("WebRTC unavailable"); return;}
    let closed=false;
    const pc=new RTCPeerConnection();
    const player=new Audio();
    player.autoplay=true;
    audio.current=player;
    pc.addTransceiver("audio",{direction:"recvonly"});
    const dc=pc.createDataChannel("oai-events");
    channel.current=dc;
    const stop=()=>{
      closed=true;
      player.pause();
      player.srcObject=null;
      audio.current=null;
      channel.current=null;
      dc.close();
      pc.close();
    };
    const fail=message=>{
      if(closed)return;
      setStatus(message);
      setSpeaking(false);
      stop();
    };
    const timeout=setTimeout(()=>fail("Connection timed out"),24000);
    pc.ontrack=e=>{
      if(closed)return;
      player.srcObject=e.streams[0] || new MediaStream([e.track]);
      player.play().catch(()=>fail("Browser blocked audio playback"));
    };
    pc.onconnectionstatechange=()=>{
      if(pc.connectionState==="failed") fail("AI connection lost");
    };
    dc.onopen=()=>{clearTimeout(timeout); if(!closed)setStatus("AI on air");};
    dc.onclose=()=>fail("AI connection closed");
    dc.onmessage=e=>{
      if(closed)return;
      const msg=JSON.parse(e.data);
      if(msg.type==="response.done"){
        busy.current=false;
        if(msg.response?.status==="failed")fail("Voice generation failed");
      }
      if(msg.type==="error" && !["response_cancel_not_active","output_audio_buffer_not_active"].includes(msg.error?.code))fail("Voice request failed");
      if(msg.type==="output_audio_buffer.started")setSpeaking(true);
      if(["output_audio_buffer.stopped","output_audio_buffer.cleared"].includes(msg.type))setSpeaking(false);
      if(msg.type==="response.output_audio_transcript.delta")setCaption(c=>({
        id:msg.item_id,text:(c?.id===msg.item_id?c.text:"")+msg.delta,_at:Date.now(),speaker:"pbp"}));
    };
    setStatus("Connecting AI…");
    (async()=>{
      const offer=await pc.createOffer();
      if(closed)return;
      await pc.setLocalDescription(offer);
      const r=await api.post("/api/franchise/live/ai-booth",{sdp:offer.sdp},
        {headers:{"X-Franchise-Session":sessionId},timeout:20000});
      if(!closed)await pc.setRemoteDescription({type:"answer",sdp:r.data.sdp});
    })().catch(err=>fail(typeof err.response?.data?.detail==="string"?err.response.data.detail:"AI connection unavailable"));
    return ()=>{clearTimeout(timeout); if(!closed)stop();};
  },[enabled,sessionId]);
  useEffect(()=>{
    if(audio.current){
      audio.current.volume=volume;
      audio.current.muted=paused;
    }
    if(paused && ready && channel.current?.readyState==="open"){
      if(busy.current)channel.current.send(JSON.stringify({type:"response.cancel"}));
      channel.current.send(JSON.stringify({type:"output_audio_buffer.clear"}));
    }
  },[volume,paused,ready,enabled]);
  useEffect(()=>{
    const from=last.current;
    last.current=latest;
    const dc=channel.current;
    if(!ready || paused || dc?.readyState!=="open" || from>=latest)return;
    const play=events.filter(e=>e.seq>from && priority[e.type]).sort((a,b)=>priority[b.type]-priority[a.type] || b.seq-a.seq)[0];
    if(!play)return;
    const major=priority[play.type]>=4;
    if(!major && (busy.current || speaking || Date.now()-lastCall.current<6500 || (speed>2 && priority[play.type]<3)))return;
    const send=msg=>dc.send(JSON.stringify(msg));
    if(busy.current)send({type:"response.cancel"});
    if(speaking || busy.current)send({type:"output_audio_buffer.clear"});
    lastCall.current=Date.now();
    busy.current=true;
    const tone=play.type==="goal"?"Excited goal call":major?"Decisive call":"Conversational rinkside observation";
    send({type:"response.create",response:{conversation:"none",output_modalities:["audio"],
      input:[{type:"message",role:"user",content:[{type:"input_text",
        text: tone+". Speak in language "+lang+". One sentence, under 14 words. Use only these facts. "+JSON.stringify(broadcastFacts(play,teams,score))}]}]}});
  },[ready,paused,latest,events,teams,score,lang,speed,speaking]);
  return {status,speaking,caption,ready};
}

