import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { getBurnerState, postBurnerMessage, previewBurnerPost } from "../../../services/franchiseService";

// Highlighting uses the server's own weights (burner state payload), so the preview
// marks exactly the words the risk score counts (bug F10).

function tokenize(text) {
  return String(text || "").split(/(\s+)/);
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

function highlightHtml(text, weights = {}, names = new Set()) {
  return tokenize(text)
    .map((raw) => {
      const chunk = escapeHtml(raw);
      if (!raw.trim()) return chunk;
      const bare = raw.toLowerCase().replace(/[^a-z']/g, "");
      const w = Number(weights[bare]) || 0;
      if (w >= 16) return `<mark class="burner-hl burner-hl--danger">${chunk}</mark>`;
      if (w > 0) return `<mark class="burner-hl burner-hl--warn">${chunk}</mark>`;
      if (names.has(bare)) return `<mark class="burner-hl burner-hl--warn" title="Named in a live storyline">${chunk}</mark>`;
      return chunk;
    })
    .join("");
}

function riskBand(risk) {
  if (risk < 35) return "low";
  if (risk < 60) return "mid";
  return "high";
}

function outcomeCopy(band, marketLabel, caught = false) {
  const m = marketLabel || "this market";
  if (caught) {
    if (band === "high") return `Big trouble in ${m}. The owner and the fans both lose faith in you.`;
    if (band === "mid") return "It gets linked to the front office and the papers run it for a few days.";
    return "People notice, and they keep watching you.";
  }
  if (band === "high") return "A bold post. The fans move your way.";
  if (band === "mid") return "The noise dies down a little. They still get more suspicious.";
  return "Hardly anybody notices. Not much to win, not much to lose.";
}

export default function BurnerPanel({ sessionId, marketProfiles, defaultMarketKey, onPosted }) {
  const [state, setState] = useState(null);
  const [text, setText] = useState("");
  // Your club's market always applies; it isn't a dial you can turn (bug U5).
  const [marketKey, setMarketKey] = useState(defaultMarketKey || "default");
  const [previewRisk, setPreviewRisk] = useState(0);
  const [preview, setPreview] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const backdropRef = useRef(null);
  const textareaRef = useRef(null);

  const load = useCallback(async () => {
    try {
      const data = await getBurnerState(sessionId);
      setState(data);
      if (data?.default_market_key) setMarketKey(data.default_market_key);
    } catch (e) {
      setError("The account did not load. Open this page again.");
    }
  }, [sessionId]);

  useEffect(() => {
    load();
  }, [load]);

  useEffect(() => {
    if (!text.trim()) {
      setPreviewRisk(0);
      setPreview(null);
      return undefined;
    }
    const t = setTimeout(async () => {
      try {
        const res = await previewBurnerPost(text, marketKey, sessionId);
        setPreviewRisk(Number(res?.risk) || 0);
        setPreview(res || null);
      } catch {
        setPreviewRisk(0);
        setPreview(null);
      }
    }, 450);
    return () => clearTimeout(t);
  }, [text, marketKey, sessionId]);

  const syncScroll = () => {
    if (backdropRef.current && textareaRef.current) {
      backdropRef.current.scrollTop = textareaRef.current.scrollTop;
      backdropRef.current.scrollLeft = textareaRef.current.scrollLeft;
    }
  };

  const weights = useMemo(() => (state?.risky_words && typeof state.risky_words === "object" ? state.risky_words : {}), [state?.risky_words]);
  const nameSet = useMemo(() => new Set((state?.storyline_names || []).map((n) => String(n).toLowerCase())), [state?.storyline_names]);

  const band = riskBand(previewRisk);
  const marketLabel = state?.default_market_label || (marketProfiles && marketProfiles[marketKey]?.label) || marketKey;
  const canPost = state ? state.can_post !== false : true;
  const hypeCount = Number(state?.recent_hype_posts) || 0;

  const handlePost = async () => {
    if (!text.trim()) {
      setError("Write something before you post it.");
      return;
    }
    setBusy(true);
    setError("");
    try {
      const res = await postBurnerMessage(text, marketKey, sessionId);
      setText("");
      if (onPosted) onPosted(res);
      // Reload the real numbers instead of guessing the suspicion bump (bug F10).
      await load();
    } catch (e) {
      // Show the server's reason (bug F11), e.g. a burned account's cooldown.
      setError(e?.response?.data?.detail || "The post did not go up. Try again.");
    } finally {
      setBusy(false);
    }
  };

  const investigation = state?.investigation || {};
  const posts = Array.isArray(state?.posts) ? state.posts.slice(-5).reverse() : [];

  const suspicion = Math.round(Number(state?.suspicion_score) || 0);
  const risk = Math.max(0, Math.min(100, Math.round(previewRisk)));

  return (
    <div className="sn-burner">
      <section className="sn-desk">
        <h3>{state?.handle || "Your secret account"}</h3>
        <p>Post as a nobody. If the post lands, the fans move your way. If they trace it to you, everybody finds out.</p>
        {state?.exposed ? <p className="sn-alert">This account was traced to you. {state?.days_until_new_account ? `You can open a new one in ${state.days_until_new_account} days.` : "You can open a new one now."}</p> : null}
        {hypeCount >= 2 ? <p className="sn-alert is-soft">{hypeCount} posts this week praising the club. That starts to look like the front office, and each one does less.</p> : null}
        <div className="burner-composer">
          <div
            ref={backdropRef}
            className="burner-composer__backdrop"
            aria-hidden
            dangerouslySetInnerHTML={{ __html: highlightHtml(text || " ", weights, nameSet) }}
          />
          <textarea
            ref={textareaRef}
            className="burner-composer__input"
            aria-label="Your post"
            value={text}
            onChange={(e) => setText(e.target.value.slice(0, 280))}
            onScroll={syncScroll}
            placeholder="Write something nobody could trace to you."
            rows={5}
          />
        </div>
        {error ? <p className="sn-alert" role="alert">{error}</p> : null}
        <div className="sn-desk__send">
          <button type="button" className="dk-btn is-go is-big" disabled={busy || !canPost || !text.trim()} onClick={handlePost}>
            {busy ? "Posting" : state?.exposed && canPost ? "Open a new account and post" : "Post it"}
          </button>
          <span>{280 - text.length} letters left. Marked words make you easier to trace.</span>
        </div>
        <h3>Posts so far</h3>
        {posts.length ? posts.map((row, idx) => (
          <div key={`${row.day}-${idx}`} className={`sn-past ${row.caught ? "is-caught" : ""}`}>
            <b>{row.caught ? "Traced to you" : "Got away with it"}</b>
            <p>{row.text}</p>
            {row.outcome ? <small>{row.outcome}</small> : null}
          </div>
        )) : <p className="dk-none">You have not posted from this account yet.</p>}
      </section>
      <aside className="sn-risk">
        <div className="sn-meter">
          <span>How suspicious they are</span><b>{suspicion}</b>
          <i><u style={{ width: `${Math.min(100, suspicion)}%` }} /></i>
          {investigation?.reporter_id ? <p>{investigation.reporter_name || "A reporter"} is looking into it. {Math.round(Number(investigation.progress) || 0)}% of the way there.</p> : null}
        </div>
        <div className={`sn-meter is-${band}`}>
          <span>Risk of this post</span><b>{risk}</b>
          <i><u style={{ width: `${risk}%` }} /></i>
          {preview?.catch_pct != null ? <p>{preview.catch_pct}% chance they catch you on this one.</p> : <p>Start writing to see the risk.</p>}
          {preview?.tone ? <p>Reads as {String(preview.tone).replace(/_/g, " ")}{Array.isArray(preview.targets) && preview.targets.length ? `, about ${preview.targets.join(", ")}` : ""}.</p> : null}
        </div>
        <div className="sn-if is-good"><b>If it lands</b><p>{preview?.if_lands || outcomeCopy(band, marketLabel, false)}</p></div>
        <div className="sn-if is-bad"><b>If they catch you</b><p>{preview?.if_caught || outcomeCopy(band, marketLabel, true)}</p></div>
      </aside>
    </div>
  );
}
