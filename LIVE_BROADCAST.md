# AI broadcast for Live Sim

The AI booth is optional and off by default. It requires a local desktop browser, a network connection and a funded OpenAI API project with Realtime access. Usage is billed to that project. A ChatGPT subscription alone does not configure the game.

## Start the local game

Save any open franchise and stop the current API normally before restarting. In PowerShell from the game folder, use the following commands. The key is entered at a hidden prompt. Do not paste a key into a chat, source file or browser.

```powershell
$secret = Read-Host 'OpenAI API key' -AsSecureString
$env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new('', $secret).Password
$env:NHL_AI_BOOTH = '1'
try {
    & .\backend\start_api.ps1
} finally {
    Remove-Item Env:OPENAI_API_KEY, Env:NHL_AI_BOOTH -ErrorAction SilentlyContinue
    $secret.Dispose()
}
```

Start the frontend as usual in a separate terminal. Open the game on localhost. Choose Calendar → Live Sim → Sound on, open the commentary menu, then check **Generate live commentary**. The AI setting starts off each time the live screen opens. The audio model defaults to `gpt-realtime-2.1`. The optional server variable `NHL_BOOTH_MODEL` can select another compatible Realtime audio model.

## What happens during a game

The server exchanges a WebRTC offer for a session. The browser requests a receive-only audio track, with no microphone. It sends selected game facts directly to OpenAI as they appear on screen. This can include team codes, player names, score, time, shots, penalties and milestones. The API key stays on the server. The model produces an improvised AI voice and transcript. It cannot change the result or control the game.

Routine calls are spaced out. Higher speeds favor scoring chances and important plays. Goals can interrupt an earlier call. Pause clears queued audio. Generated calls may lag or contain mistakes. The scoreboard and event log are authoritative.

Switch off **Generate live commentary** to close the AI connection and use the existing booth. Mute all or exit Live Sim to disconnect. Quick Sim and Fast Sim do not use the AI connection.

If the status shows offline, open the audio menu to see the reason. Check that the backend inherited the two environment variables, the game is open locally, and Realtime access is available. A failed connection leaves game captions available. Avoid repeated reconnects within ten seconds.

[Realtime WebRTC guide](https://developers.openai.com/api/docs/guides/realtime-webrtc) · [API pricing](https://openai.com/api/pricing/)

