// Browser conversation mode (v3) — continuous mic over WebSocket, TTS back down.
//
// The WS connection IS the mode switch (tmp/v3-conversation-websocket.md,
// pitfall 5): open = enter browser conversation mode server-side, close = exit.
// Tab close / crash / network drop all land in the same server teardown, and
// the sidebar buttons reflect through the conversation_mode_changed SSE event
// like every other state change — this module never touches button state.
//
// Upstream:   getUserMedia (AEC+NS on) -> AudioWorklet batches -> downsample to
//             16k int16 on the main thread -> binary WS frames.
// Downstream: tts_chunk JSON frames -> audio.js streaming-TTS machinery
//             (startTtsStream/enqueueTtsChunk/endTtsStream — same code path as
//             SSE-relayed TTS, including the stream_id preempt/straggler guards).
// Drain:      server sends turn_audio_done after the last chunk; we reply
//             playback_done once local playback goes idle so the server's
//             sink.wait() can end the turn when SHE'S done talking, not when
//             the last byte left the socket (pitfall 3).
// Drops:      `wanted` is the user's intent — only start()/stop() change it, and
//             every deliberate Off (sidebar, mic button, server bye/replaced)
//             runs stop(). A close while still wanted is a DROP: the mic stays
//             warm and only the socket comes back; the server parks the session
//             (BROWSER_GRACE_S) so a quick return resumes it with no mode flap.
// Restarts:   this DEVICE remembers it chose Browser (localStorage FLAG); the
//             server remembers the switch's last choice. Both = convo.js
//             resumes it on page load (start({auto})) — only the tab's own
//             device, never every open tab.
import * as audio from '../audio.js';
import { showToast } from '../shared/toast.js';
import { flash } from '../shared/notify.js';
import { micAudio, micWhy } from '../shared/mic-words.js';
import { getViewedChat } from '../core/bound-chat.js';

const TARGET_RATE = 16000;
const RETRY_MS = [2000, 5000, 10000, 20000, 30000];   // then every 30 s
const GIVE_UP_MS = 10 * 60 * 1000;
const REFUSALS = new Set([4401, 4409, 4500]);        // not logged in / local mode / start failed
const CLOSE_WORDS = {
    4401: 'You were signed out. Reload the page and sign in, then turn Conversation mode back on.',
    4409: "Conversation mode is already on with Sapphire's own mic (Local). Pick Off first, then Browser.",
    4500: "Sapphire couldn't start Conversation mode. Try again; if it keeps failing, restart Sapphire.",
};

let ws = null;
let ctx = null;
let mediaStream = null;
let srcNode = null;
let workletNode = null;
let lastStreamId = null;
let turnOpen = false;   // fallback stream tracking when chunks carry no stream_id
let idlePoll = null;
let wanted = false;
let neonChat = null;
let voicePlayer = null;
let ready = false;
let micMonitor = null;
export const isNeon = () => !!neonChat;
// Speaker bleed can trip voice detection on an iPhone. Keep the other
// browser and Gemini routes interruptible by speech.
const iphone = /iPhone/i.test(navigator.userAgent) || navigator.platform === 'iPhone';
export const manualStopOnly = () => iphone && isNeon();

const FLAG = 'sapphire-convo-browser';
const _remember = (on) => {
    try { on ? localStorage.setItem(FLAG, '1') : localStorage.removeItem(FLAG); } catch {}
};
export const remembered = () => { try { return localStorage.getItem(FLAG) === '1'; } catch { return false; } };
export const forget = () => _remember(false);
let retryTimer = null;
let retries = 0;
let droppedAt = 0;

export const isActive = () => !!ws && ws.readyState === WebSocket.OPEN;
export const isWanted = () => wanted;      // on, or between retries — truer than the SSE echo for this tab

// The ONE deliberate exit. Tears down synchronously, so a quick stop()->start()
// can't have the old socket's late onclose touch the new session.
export const stop = () => {
    wanted = false;
    if (neonChat && (turnOpen || idlePoll)) audio.stop(true);
    neonChat = null;
    ready = false;
    turnOpen = false;
    _remember(false);
    _teardown();
};

const _teardown = () => {
    micMonitor?.close();
    micMonitor = null;
    if (voicePlayer) {
        voicePlayer.pause();
        voicePlayer.removeAttribute('src');
        voicePlayer = null;
    }
    if (retryTimer) { clearTimeout(retryTimer); retryTimer = null; }
    if (idlePoll) { clearInterval(idlePoll); idlePoll = null; }
    try { srcNode?.disconnect(); } catch {}
    try { workletNode?.disconnect(); } catch {}
    srcNode = workletNode = null;
    if (ctx) { try { ctx.close(); } catch {} ctx = null; }
    if (mediaStream) { mediaStream.getTracks().forEach(t => t.stop()); mediaStream = null; }
    const w = ws;
    ws = null;
    try { w?.close(1000, 'off'); } catch {}
};

// Linear-interp downsample (same approach as the push-to-talk path in audio.js).
const _downsample = (buf, from, to) => {
    if (from === to) return buf;
    const ratio = from / to;
    const n = Math.round(buf.length / ratio);
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
        const src = i * ratio;
        const lo = Math.floor(src);
        const hi = Math.min(lo + 1, buf.length - 1);
        const t = src - lo;
        out[i] = buf[lo] * (1 - t) + buf[hi] * t;
    }
    return out;
};

const _toInt16 = (f32) => {
    const i16 = new Int16Array(f32.length);
    for (let i = 0; i < f32.length; i++) {
        const s = Math.max(-1, Math.min(1, f32[i]));
        i16[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
    }
    return i16;
};

// After turn_audio_done: report playback_done once the chunk queue goes idle.
// Replying ONLY to turn_audio_done (never after barge_stop) is what keeps a
// stale reply from leaking into the next turn — see browser_source.py.
const _watchForIdle = () => {
    if (idlePoll) clearInterval(idlePoll);
    idlePoll = setInterval(() => {
        if (!audio.isTtsPlaying()) {
            clearInterval(idlePoll);
            idlePoll = null;
            try { ws?.send(JSON.stringify({ type: 'playback_done' })); } catch {}
        }
    }, 100);
};

// The meter reflects audio that reached the speech detector. Keep the
// device name and troubleshooting prompts local to the capturing tab.
function monitorMic(track) {
    const panel = document.getElementById('gemini-mic');
    if (!panel || !track) return null;
    const meter = panel.querySelector('meter');
    const status = panel.querySelector('.mic-status');
    panel.querySelector('.mic-flyout-label').textContent = track.label || 'Browser mic';
    panel.hidden = false;
    meter.value = 0;
    status.textContent = 'Waiting for audio…';
    const settings = window.__managed ? 'STT' : 'Audio';
    const hint = `Check mute or choose a mic in Settings › ${settings} › Browser Mic.`;
    const ended = () => {
        stop();
        flash('Microphone disconnected. ' + hint, 'warning', 8);
    };
    track.addEventListener('ended', ended);
    const started = Date.now();
    let timeout, hadSignal = false, warned = false;
    function watch() {
        clearTimeout(timeout);
        timeout = setTimeout(() => {
            meter.value = 0;
            status.textContent = 'No audio packets received. Turn Gemini voice off and on again.';
            flash(status.textContent, 'warning', 8);
        }, 4000);
    }
    watch();
    return {
        update({ peak, speech }) {
            watch();
            const paused = manualStopOnly() && (turnOpen || idlePoll);
            if (peak) hadSignal = true;
            meter.value = paused ? 0 : Math.sqrt(peak / 32768);
            if (paused) status.textContent = 'Mic paused during reply. Tap Stop to interrupt.';
            else if (track.muted || (!hadSignal && Date.now() - started > 6000)) {
                status.textContent = 'No mic signal. ' + hint;
                if (!warned) flash(status.textContent, 'warning', 8);
                warned = true;
            } else {
                status.textContent = speech ? 'Speech detected' : peak ? 'Sound detected' : 'Quiet';
            }
        },
        close() {
            clearTimeout(timeout);
            track.removeEventListener('ended', ended);
            panel.hidden = true;
            panel.querySelector('.mic-flyout-label').textContent = '';
        },
    };
}

const _onMessage = (msg) => {
    switch (msg.type) {
        case 'ready':
            ready = true;
            micMonitor = monitorMic(mediaStream.getAudioTracks()[0]);
            flash(manualStopOnly() ? 'Gemini voice connected. Tap Stop to interrupt a reply.'
                                   : 'Gemini voice connected. The mic menu shows incoming audio.', 'info');
            break;
        case 'mic_level':
            micMonitor?.update(msg);
            break;
        case 'notice':
            showToast(msg.msg, 'warning');
            break;
        case 'tts_chunk': {
            const sid = msg.stream_id || null;
            if ((sid && sid !== lastStreamId) || (!sid && !turnOpen)) {
                lastStreamId = sid;
                turnOpen = true;
                if (idlePoll) { clearInterval(idlePoll); idlePoll = null; } // new turn cancels pending report
                audio.startTtsStream({ stream_id: sid }, voicePlayer);
            }
            audio.enqueueTtsChunk(msg);
            break;
        }
        case 'turn_audio_done':
            turnOpen = false;
            audio.endTtsStream({ stream_id: lastStreamId });
            _watchForIdle();
            break;
        case 'barge_stop':
            turnOpen = false;
            if (idlePoll) { clearInterval(idlePoll); idlePoll = null; }
            audio.stop(true);   // halts current element + flushes queue + sets stopped-stream guard
            break;
        case 'replaced':
        case 'bye':
            stop();
            break;
        case 'error':
            if (neonChat) {
                showToast(msg.msg, 'error');
                stop();
                return;
            }
            console.error('[CONV-WS] server error:', msg.msg);   // the close code that follows says it
            break;
    }
};

// `auto` = a resume on page load, not a click: failures stay quiet (no alert),
// and an AudioContext the browser holds suspended until a gesture wakes on one.
export const start = async ({ auto = false, neon = false, player = null } = {}) => {
    const chat = neon ? getViewedChat() : null;
    if (neon && !chat) {
        showToast('Open a non-private chat to start Gemini voice.', 'warning');
        return false;
    }
    if (wanted) {                       // already on — or between retries: reconnect now
        if (!ws) { clearTimeout(retryTimer); retryTimer = null; _connect(); }
        return true;
    }
    try {
        mediaStream = await navigator.mediaDevices.getUserMedia({
            audio: micAudio({ channelCount: 1, echoCancellation: true, noiseSuppression: true }),
        });
    } catch (e) {
        console.error('[CONV-WS] mic access failed:', e);
        if (auto) return false;
        showToast(await micWhy(e), 'error');
        return false;
    }
    try {
        ctx = new AudioContext();
        const v = window.__v ? `?v=${window.__v}` : '';
        await ctx.audioWorklet.addModule(`/static/features/conv-capture-worklet.js${v}`);
        srcNode = ctx.createMediaStreamSource(mediaStream);
        workletNode = new AudioWorkletNode(ctx, 'conv-capture');
        srcNode.connect(workletNode);
        workletNode.connect(ctx.destination);   // silent output; keeps the graph pulled
        if (ctx.state === 'suspended') _wakeOnGesture();
    } catch (e) {
        console.error('[CONV-WS] capture setup failed:', e);
        _teardown();
        if (!auto) showToast("Conversation mode couldn't start the mic. Reload the page and try again.", 'error');
        return false;
    }
    neonChat = chat;
    voicePlayer = neon ? player : null;
    ready = !neon;
    const rate = ctx.sampleRate;
    workletNode.port.onmessage = (e) => {
        if (!ws || ws.readyState !== WebSocket.OPEN) return;   // dropped: frames go nowhere
        if (!ready) return;
        if (neonChat && getViewedChat() !== neonChat) {
            stop();
            showToast('Gemini voice stopped because the chat changed.', 'info');
            return;
        }
        const i16 = _toInt16(_downsample(e.data, rate, TARGET_RATE));
        // Keep the detector fed with silence through the playback tail so
        // speaker echo is neither an interruption nor the next message.
        if (manualStopOnly() && (turnOpen || idlePoll)) i16.fill(0);
        try { ws.send(i16.buffer); } catch {}
    };
    wanted = true;
    _remember(!neon);
    retries = 0;
    droppedAt = 0;
    _connect();
    return true;
};

// No click yet this page load: the browser holds audio until one. Any first
// click or key wakes capture (and her playback with it).
const _wakeOnGesture = () => {
    showToast('Conversation mode is back on — click anywhere to wake the mic', 'info');
    const wake = () => {
        window.removeEventListener('pointerdown', wake, true);
        window.removeEventListener('keydown', wake, true);
        ctx?.resume().catch(() => {});
    };
    window.addEventListener('pointerdown', wake, true);
    window.addEventListener('keydown', wake, true);
};

const _connect = () => {
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const sock = new WebSocket(`${proto}//${location.host}/ws/conversation${neonChat ? '?neon=1' : ''}`);
    sock.binaryType = 'arraybuffer';
    ws = sock;

    sock.onopen = () => {
        if (sock !== ws) return;
        // Safari's media element reloads on each WAV. Ask for one file per
        // spoken phrase. Web Audio can schedule smaller segments gaplessly.
        if (neonChat) sock.send(JSON.stringify({
            chat: neonChat, whole_phrases: !!voicePlayer, manual_stop: manualStopOnly(),
        }));
        if (ctx?.state === 'suspended') ctx.resume().catch(() => {});
        console.log(`[CONV-WS] connected (capture @${ctx?.sampleRate}Hz -> 16k)` +
                    (droppedAt ? ` after a ${Math.round((Date.now() - droppedAt) / 1000)}s drop` : ''));
        retries = 0;
        droppedAt = 0;
    };
    sock.onmessage = (e) => {
        if (sock !== ws || typeof e.data !== 'string') return;   // a superseded socket's late "bye" must not stop us
        let msg;
        try { msg = JSON.parse(e.data); } catch { return; }
        _onMessage(msg);
    };
    sock.onclose = (e) => {
        console.log(`[CONV-WS] closed (${e.code}${e.reason ? ' ' + e.reason : ''})`);
        if (sock !== ws) return;        // stop() already tore this one down
        ws = null;
        if (neonChat) {
            stop();
            showToast('Gemini voice disconnected. Select it again to resume.', 'warning');
            return;
        }
        const refused = CLOSE_WORDS[e.code];
        if (refused) showToast(refused, 'error');
        if (!wanted || REFUSALS.has(e.code)) { stop(); return; }
        _scheduleRetry();
    };
    sock.onerror = () => { /* onclose follows with the code */ };
};

// The chat hands-free was talking in when the connection dropped. A server
// restart comes back with the vault locked on an ordinary chat: the mic must
// not go on talking there by itself as if nothing happened.
let chatAtDrop = null;
const _sameChatStill = async () => {
    if (!chatAtDrop) return true;
    try {
        const r = await fetch('/api/status');
        if (!r.ok) return true;                 // not back yet: the retry loop decides
        const now = (await r.json())?.active_chat;
        return !now || now === chatAtDrop;
    } catch { return true; }
};

const _scheduleRetry = () => {
    if (idlePoll) { clearInterval(idlePoll); idlePoll = null; }
    turnOpen = false;
    if (!droppedAt) { droppedAt = Date.now(); chatAtDrop = getViewedChat(); }
    if (Date.now() - droppedAt > GIVE_UP_MS) {
        wanted = false;                 // not stop(): the server being away isn't the user's Off --
        _teardown();                    // keep the device flag so a reload once it's back resumes

        showToast('Conversation mode lost its connection — turn it back on when the server is back', 'error');
        return;
    }
    const ms = RETRY_MS[Math.min(retries++, RETRY_MS.length - 1)];
    console.warn(`[CONV-WS] dropped — reconnecting in ${ms / 1000}s`);
    retryTimer = setTimeout(async () => {
        retryTimer = null;
        if (!wanted) return;
        if (!(await _sameChatStill())) {
            stop();
            showToast('Conversation mode was turned off: the chat changed while it was disconnected. Turn it on again to talk here.', 'warning', 9000);
            return;
        }
        if (wanted) _connect();
    }, ms);
};
