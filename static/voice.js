/* Talking with Hestia in the browser, used by the chat page and by the big screen. The page brings the elements whose ids begin with
   "vc" and these names: apiKey, handleUnauthorized, addBubble, setBubbleText, HestiaApp and, if it has a picture, Hearth. */
// ── Live voice chat — talk to Hestia like a phone call ─────────────
// Hands-free: the page listens, notices when you start and stop talking (a voice-activity detector that adapts to
// your room's noise), sends what you said, and plays her reply sentence by sentence as it's written. Start talking
// while she's speaking and she stops and listens. Server speech recognition and voice are used when this Hestia
// has them; otherwise the browser's own speech recognition and voice stand in.
const VoiceChat = (function () {
  const $ = id => document.getElementById(id);
  const S = { on: false, state: 'idle', ctx: null, stream: null, node: null, src: null, analyser: null, caps: null,
    frames: [], preroll: [], speaking: false, speechMs: 0, silenceMs: 0, floor: 0.004, muted: false, ptt: false,
    pttDown: false, abort: null, playing: [], nextAt: 0, level: 0, outLevel: 0, turnId: 0, browserRec: null, raf: 0,
    wake: false, awakeUntil: 0, asleep: false, checkId: 0, verdict: null, held: null, skip: false, lock: null, look: 0, sure: null, before: '', beforeTimer: 0, asked: false };
  const FRAME_MS = 20, START_MS = 120, END_MS = 750, LOOK_MS = [220, 440], SURE = [0.8, 0.6], PATIENT_MS = 1500, PREROLL_MS = 400, MAX_MS = 30000, MIN_SPEECH_MS = 280,
    CHECK_MS = 1700, AWAKE_MS = 8000;      // only this much is sent to find out whether you said "Hey Hestia"

  function setState(st, label) {
    S.state = st;
    $('vc-state').textContent = label || ({ listening: 'Listening…', hearing: 'Hearing you…', thinking: 'Thinking…',
      speaking: 'Speaking — talk to interrupt', muted: 'Mic muted', waiting: 'Say “Hey Hestia”', idle: '' }[st] || '');
  }
  const rest = () => S.muted ? 'muted' : S.wake && Date.now() >= S.awakeUntil ? 'waiting' : 'listening';
  function stayAwake() {                    // after an answer you can go on for a while without the words
    S.awakeUntil = Date.now() + AWAKE_MS;
    setTimeout(() => { if (S.on && S.wake && S.state === 'listening' && Date.now() >= S.awakeUntil) setState('waiting'); }, AWAKE_MS + 50);
  }
  async function screenOn() {
    try { if (S.on && S.wake && navigator.wakeLock && !document.hidden) S.lock = await navigator.wakeLock.request('screen'); } catch (_) { /* the phone decides */ }
    if (S.ctx && S.ctx.state === 'suspended') S.ctx.resume().catch(() => {});
  }
  document.addEventListener('visibilitychange', () => { if (S.on && !document.hidden) screenOn(); });
  function setWake(on) {
    S.wake = on; S.awakeUntil = 0;
    const b = $('vc-wake'); b.classList.toggle('active', on); b.setAttribute('aria-pressed', on);
    try { localStorage.setItem('hestia_wake', on ? '1' : ''); } catch (_) { /* no storage */ }
    $('vc-hint').textContent = on ? 'Say “Hey Hestia” and what you want in one breath. This works while this page is open; the screen stays on. For a phone in your pocket, see Devices, "Hey Hestia on a phone".' : 'Just talk. She answers as soon as you pause, and you can interrupt her any time by speaking.';
    if (S.on) { setState(rest()); screenOn(); if (!on && S.lock) { S.lock.release().catch(() => {}); S.lock = null; } }
  }
  function chirp() {
    if (!S.ctx) return;
    const o = S.ctx.createOscillator(), v = S.ctx.createGain(); o.frequency.value = 880; v.gain.setValueAtTime(0.12, S.ctx.currentTime); v.gain.exponentialRampToValueAtTime(0.001, S.ctx.currentTime + 0.18);
    o.connect(v); v.connect(S.ctx.destination); o.start(); o.stop(S.ctx.currentTime + 0.2);
  }
  async function check(frames) {            // is it "Hey Hestia"? Everything else is forgotten, here and there
    const id = ++S.checkId; S.verdict = null;
    const fd = new FormData(); fd.append('audio', encodeWav(frames, S.ctx.sampleRate), 'start.wav'); fd.append('wake', 'check');
    let yes = false;
    try { const r = await fetch('/api/voice/converse', { method: 'POST', body: fd, headers: headers() }); if (r.status === 401) { handleUnauthorized(); close(); return; } yes = r.ok && JSON.parse(await r.text()).t === 'awake'; } catch (_) { /* no connection */ }
    if (id !== S.checkId || !S.on) return;
    S.verdict = yes;
    if (yes) { chirp(); setState('hearing', 'Go ahead…'); if (S.held) { const h = S.held; S.held = null; send({ audio: encodeWav(h, S.ctx.sampleRate), wake: true }); } }
    else { S.held = null; if (S.speaking) { S.frames = []; S.speaking = false; S.skip = true; S.silenceMs = 0; } setState('waiting'); }
  }
  function headers() { return apiKey ? { 'X-API-Key': apiKey } : {}; }

  async function open(opts = {}) {
    if (S.on) return;
    let was = false; try { was = !!localStorage.getItem('hestia_wake'); } catch (_) { /* no storage */ }
    setWake(opts.wake === undefined ? was : opts.wake);
    $('vc').classList.add('on');
    S.on = true; setState('idle', 'Starting…');
    try { S.caps = await (await fetch('/api/voice/capabilities', { headers: headers() })).json(); }
    catch (_) { S.caps = { stt: false, tts: false, stream: true }; }
    try {
      S.ctx = new (window.AudioContext || window.webkitAudioContext)();
      S.stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 } });
    } catch (e) { setState('idle', 'Microphone access was refused.'); return; }
    S.src = S.ctx.createMediaStreamSource(S.stream);
    S.analyser = S.ctx.createAnalyser(); S.analyser.fftSize = 512;
    S.out = S.ctx.createGain(); S.outAnalyser = S.ctx.createAnalyser(); S.outAnalyser.fftSize = 512;
    S.out.connect(S.outAnalyser); S.outAnalyser.connect(S.ctx.destination);
    S.src.connect(S.analyser);
    const frameLen = Math.round(S.ctx.sampleRate * FRAME_MS / 1000);
    let acc = new Float32Array(0);
    const onSamples = data => {
      const merged = new Float32Array(acc.length + data.length); merged.set(acc); merged.set(data, acc.length); acc = merged;
      while (acc.length >= frameLen) { onFrame(acc.slice(0, frameLen)); acc = acc.slice(frameLen); }
    };
    try {
      const code = `class Tap extends AudioWorkletProcessor { process(i) { if (i[0] && i[0][0]) this.port.postMessage(i[0][0].slice(0)); return true; } } registerProcessor('hestia-tap', Tap);`;
      await S.ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([code], { type: 'application/javascript' })));
      S.node = new AudioWorkletNode(S.ctx, 'hestia-tap');
      S.node.port.onmessage = e => onSamples(e.data);
      S.src.connect(S.node);
    } catch (_) {
      S.node = S.ctx.createScriptProcessor(2048, 1, 1);
      S.node.onaudioprocess = e => onSamples(e.inputBuffer.getChannelData(0));
      S.src.connect(S.node); S.node.connect(S.ctx.destination);
    }
    if (!S.caps.stt) startBrowserRecognition();
    setState(rest()); screenOn();
    if (S.ctx.state === 'suspended') { setState('idle', 'Tap the circle to start'); S.ctx.onstatechange = () => { if (S.on && S.ctx.state === 'running' && S.state === 'idle') setState(rest()); }; }
    if (!S.caps.stt && !S.browserRec) setState('idle', 'Speech recognition isn\'t available here: type below and she\'ll answer out loud.');
    draw();
  }

  function close() {
    if (!S.on) return;
    S.on = false; stopPlayback(); if (S.abort) S.abort.abort();
    S.checkId++; S.held = null; S.skip = false; if (S.lock) { S.lock.release().catch(() => {}); S.lock = null; } $('vc-do').textContent = '';
    try { S.browserRec && S.browserRec.stop(); } catch (_) {}
    S.browserRec = null;
    if (S.stream) S.stream.getTracks().forEach(t => t.stop());
    try { S.ctx && S.ctx.close(); } catch (_) {}
    cancelAnimationFrame(S.raf);
    Object.assign(S, { ctx: null, stream: null, node: null, frames: [], preroll: [], speaking: false });
    $('vc').classList.remove('on'); $('vc-you').textContent = ''; $('vc-her').textContent = '';
  }

  function rms(f) { let s = 0; for (let i = 0; i < f.length; i++) s += f[i] * f[i]; return Math.sqrt(s / f.length); }

  function onFrame(f) {
    if (!S.on) return;
    const r = rms(f);
    S.level = S.level * 0.7 + r * 0.3;
    const herTurn = S.state === 'speaking' || S.state === 'thinking';
    // noise floor: follows quiet quickly, loud slowly (and not while she's talking)
    if (!S.speaking && !herTurn) S.floor = r < S.floor ? S.floor * 0.9 + r * 0.1 : S.floor * 0.998 + r * 0.002;
    if (S.muted || (S.ptt && !S.pttDown)) { if (S.speaking && S.ptt) endUtterance(); S.preroll = []; return; }
    if (S.browserRec) return;            // the browser's recogniser is doing the listening
    const thr = Math.max(0.012, S.floor * 3.2) * (herTurn ? 2.2 : 1);   // talking over her has to be clearer
    const voiced = S.ptt ? true : r > thr;
    if (S.skip) { S.silenceMs = voiced ? 0 : S.silenceMs + FRAME_MS; if (S.silenceMs < 450) return; S.skip = false; }   // wait for a pause before listening again
    if (S.held) return;                        // you finished before we knew whether you meant her
    if (!S.speaking) {
      S.preroll.push(f); if (S.preroll.length > PREROLL_MS / FRAME_MS) S.preroll.shift();
      S.speechMs = voiced ? S.speechMs + FRAME_MS : 0;
      if (S.speechMs >= (herTurn ? 220 : START_MS)) {
        if (herTurn) interrupt();
        S.speaking = true; S.frames = S.preroll.slice(); S.preroll = []; S.silenceMs = 0;
        S.asleep = S.wake && !herTurn && Date.now() >= S.awakeUntil; S.verdict = S.asleep ? undefined : true;
        if (!S.asleep) setState('hearing');
      }
      return;
    }
    S.frames.push(f);
    S.silenceMs = voiced ? 0 : S.silenceMs + FRAME_MS;
    if (voiced) { S.look = 0; S.sure = null; }
    else if (!S.ptt && !S.asleep && S.caps.turn && S.look < LOOK_MS.length && S.silenceMs >= LOOK_MS[S.look]) judge(S.look++);
    if (S.asleep && S.verdict === undefined && S.frames.length * FRAME_MS >= CHECK_MS) check(S.frames.slice());
    if ((!S.ptt && S.silenceMs >= (S.sure !== null && S.sure < 0.3 ? PATIENT_MS : END_MS)) || S.frames.length * FRAME_MS >= MAX_MS) endUtterance();
  }

  async function judge(look) {              // does it sound finished? Then there is no need to wait for a long pause
    const n = S.turnId, silent = S.silenceMs, fd = new FormData();
    fd.append('audio', encodeWav(S.frames.slice(-400), S.ctx.sampleRate), 'turn.wav');
    try {
      const r = await fetch('/api/voice/turn', { method: 'POST', body: fd, headers: headers() }), sure = r.ok ? (await r.json()).sure : null;
      if (typeof sure !== 'number' || !S.speaking || n !== S.turnId || S.silenceMs < silent) return;      // you went on talking
      S.sure = sure;
      if (sure >= SURE[look]) endUtterance();
    } catch (_) { /* the pause decides */ }
  }

  function interrupt() {
    stopPlayback(); if (S.abort) S.abort.abort();
    S.turnId++;
  }

  function endUtterance() {
    const frames = S.frames; S.frames = []; S.speaking = false; S.speechMs = 0; S.look = 0; S.sure = null;
    const voicedMs = frames.length * FRAME_MS - S.silenceMs;
    if (voicedMs < MIN_SPEECH_MS) { setState(rest()); return; }
    if (S.asleep) {
      if (S.verdict === undefined) check(frames);
      if (S.verdict !== true) { S.held = frames; return; }
    }
    send({ audio: encodeWav(frames, S.ctx.sampleRate), wake: S.asleep });
  }

  function encodeWav(frames, rate) {
    const total = frames.reduce((n, f) => n + f.length, 0), all = new Float32Array(total);
    let o = 0; frames.forEach(f => { all.set(f, o); o += f.length; });
    const ratio = rate / 16000, n = Math.floor(total / ratio), pcm = new Int16Array(n);
    for (let i = 0; i < n; i++) {               // average the samples each output sample covers (anti-alias)
      const a = Math.floor(i * ratio), b = Math.min(total, Math.floor((i + 1) * ratio));
      let s = 0; for (let j = a; j < b; j++) s += all[j];
      const v = Math.max(-1, Math.min(1, s / Math.max(1, b - a))); pcm[i] = v < 0 ? v * 0x8000 : v * 0x7fff;
    }
    const buf = new ArrayBuffer(44 + pcm.length * 2), dv = new DataView(buf);
    const str = (p, s) => { for (let i = 0; i < s.length; i++) dv.setUint8(p + i, s.charCodeAt(i)); };
    str(0, 'RIFF'); dv.setUint32(4, 36 + pcm.length * 2, true); str(8, 'WAVE'); str(12, 'fmt ');
    dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 1, true); dv.setUint32(24, 16000, true);
    dv.setUint32(28, 32000, true); dv.setUint16(32, 2, true); dv.setUint16(34, 16, true); str(36, 'data');
    dv.setUint32(40, pcm.length * 2, true); new Int16Array(buf, 44).set(pcm);
    return new Blob([buf], { type: 'audio/wav' });
  }

  const ENDINGS = /^(?:bye|goodbye|good ?night|end (?:the )?call|hang up|stop listening|that'?s all for now)[\s.!,]*(?:hestia)?[.!]*$/i;

  async function send({ audio, text, wake }) {
    const id = ++S.turnId;
    setState('thinking'); $('vc-her').textContent = ''; $('vc-do').textContent = '';
    const fd = new FormData();
    clearTimeout(S.beforeTimer);
    if (audio) { fd.append('audio', audio, 'utterance.wav'); if (!S.ptt) fd.append('patient', '1'); if (S.before) fd.append('before', S.before); } else fd.append('text', text);
    S.before = '';
    if (!S.caps.tts) fd.append('speak', '0');
    if (wake) fd.append('wake', '1');
    else if (audio && S.wake && !S.ptt && !S.asked) fd.append('open', '1');         // just after an answer: only what sounds like a request counts
    S.abort = new AbortController();
    let resp;
    try { resp = await fetch('/api/voice/converse', { method: 'POST', body: fd, headers: headers(), signal: S.abort.signal }); }
    catch (e) { if (id === S.turnId) { setState(rest()); $('vc-her').textContent = 'I can\'t be reached right now.'; } return; }
    if (resp.status === 401) { handleUnauthorized(); close(); return; }
    if (!resp.ok || !resp.body) {
      const j = await resp.json().catch(() => ({}));
      if (id === S.turnId) { setState(rest()); $('vc-her').textContent = j.error || 'That didn\'t work.'; }
      return;
    }
    const reader = resp.body.getReader(), dec = new TextDecoder();
    let buf = '', reply = '', heard = '', spokenUpTo = 0, bubble = null;
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done || id !== S.turnId) break;
        buf += dec.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf('\n')) >= 0) {
          const line = buf.slice(0, nl); buf = buf.slice(nl + 1);
          if (!line.trim()) continue;
          const ev = JSON.parse(line);
          if (ev.t === 'heard') {
            heard = ev.text || '';
            if (!heard) { setState(rest()); return; }
            $('vc-you').textContent = '“' + heard + '”';
            addBubble('🎙 ' + heard, 'user', new Date());
            if (S.wake && /^(?:stop|never ?mind|thanks?(?: you)?|that'?s (?:all|it)|no thanks?)[\s.!,]*(?:hestia)?[.!]*$/i.test(heard.trim())) { S.abort.abort(); S.awakeUntil = 0; setState('waiting'); return; }
            if (ENDINGS.test(heard.trim())) { S.abort.abort(); close(); return; }
          } else if (ev.t === 'more') {         // "remind me to ...": wait for the rest, and go on without it when none comes
              S.before = ev.text; $('vc-you').textContent = '“' + ev.text + ' …”'; stayAwake(); setState('listening', 'Go on…');
              S.beforeTimer = setTimeout(() => { if (S.on && S.before && !S.speaking) send({ text: S.before }); }, 3500); return;
            } else if (ev.t === 'asleep') { setState('waiting'); return;
          } else if (ev.t === 'yes') { $('vc-her').textContent = 'Yes?'; stayAwake(); setState('listening'); return;
          } else if (ev.t === 'do') { HestiaApp.perform(ev.do, $('vc-do'));
          } else if (ev.t === 'text') {
            reply += ev.delta; $('vc-her').textContent = reply.replace(/\*\*|`|#+ /g, '');
            if (!S.caps.tts) spokenUpTo = browserSpeak(reply, spokenUpTo, false);
          } else if (ev.t === 'audio') {
            await playWav(ev.wav, id);
          } else if (ev.t === 'done') {
            reply = ev.text || reply; S.asked = /\?\s*$/.test(reply);
            if (!S.caps.tts) browserSpeak(reply, spokenUpTo, true);
            bubble = addBubble('', 'hestia', new Date()); setBubbleText(bubble, reply || '…');
          } else if (ev.t === 'error') { $('vc-her').textContent = ev.message; }
        }
      }
    } catch (e) { /* interrupted */ }
    if (id === S.turnId) whenPlaybackEnds(() => { if (id === S.turnId && S.on) { if (S.wake) stayAwake(); setState(rest()); } });
  }

  async function playWav(b64, id) {
    if (!S.ctx || id !== S.turnId) return;
    const bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
    let audio;
    try { audio = await S.ctx.decodeAudioData(bytes.buffer); } catch (_) { return; }
    if (id !== S.turnId) return;
    const node = S.ctx.createBufferSource(); node.buffer = audio; node.connect(S.out);
    const at = Math.max(S.ctx.currentTime + 0.02, S.nextAt);
    node.start(at); S.nextAt = at + audio.duration;
    S.playing.push(node); setState('speaking');
    node.onended = () => { S.playing = S.playing.filter(n => n !== node); };
  }
  function whenPlaybackEnds(fn) {
    const wait = () => {
      if (!S.on) return;
      const busy = S.playing.length || (window.speechSynthesis && speechSynthesis.speaking);
      if (busy) setTimeout(wait, 120); else fn();
    };
    wait();
  }
  function stopPlayback() {
    S.playing.forEach(n => { try { n.stop(); } catch (_) {} }); S.playing = []; S.nextAt = 0;
    if (window.speechSynthesis) speechSynthesis.cancel();
  }

  // no server voice: the browser speaks each finished sentence
  function browserSpeak(text, from, final) {
    if (!window.speechSynthesis) return from;
    const rest = text.slice(from), m = final ? [rest] : rest.match(/^[\s\S]*?[.!?](?=\s)/);
    if (!m || !m[0].trim()) return from;
    const u = new SpeechSynthesisUtterance(m[0].replace(/\*\*|`|#+ |\[\d+\]/g, '').trim());
    u.onstart = () => setState('speaking');
    speechSynthesis.speak(u);
    return from + m[0].length;
  }

  // no server speech recognition: the browser's (Chrome, Edge, Safari)
  function startBrowserRecognition() {
    const R = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!R) return;
    const rec = new R(); rec.continuous = true; rec.interimResults = true; rec.lang = navigator.language || 'en-IN';
    rec.onresult = e => {
      const r = e.results[e.results.length - 1];
      if (S.state === 'speaking' || S.state === 'thinking') { if (r[0].transcript.trim().length > 3) interrupt(); }
      $('vc-you').textContent = r[0].transcript;
      if (r.isFinal && !S.muted && r[0].transcript.trim()) send({ text: r[0].transcript.trim(), wake: S.wake && Date.now() >= S.awakeUntil });
    };
    rec.onend = () => { if (S.on && S.browserRec === rec) try { rec.start(); } catch (_) {} };
    try { rec.start(); S.browserRec = rec; } catch (_) { S.browserRec = null; }
  }

  function draw() {
    if (S.fire === undefined) S.fire = typeof Hearth !== 'undefined' ? Hearth.create($('vc-orb')) : null;     // static/hearth.js
    const cv = $('vc-orb'), g = S.fire ? null : cv.getContext('2d'), W = cv.width, H = cv.height;
    const buf = new Uint8Array(256);
    const loop = t => {
      if (!S.on) return;
      let out = 0;
      if (S.outAnalyser) { S.outAnalyser.getByteTimeDomainData(buf); let s = 0; for (const v of buf) s += ((v - 128) / 128) ** 2; out = Math.sqrt(s / buf.length); }
      S.outLevel = S.outLevel * 0.8 + out * 0.2;
      const lvl = S.state === 'speaking' ? S.outLevel * 6 : Math.min(1, S.level * 18);
      if (S.fire) { S.fire.draw(S.state, lvl, t); S.raf = requestAnimationFrame(loop); return; }
      g.clearRect(0, 0, W, H);
      const base = W * 0.26, col = { listening: [214, 103, 63], hearing: [236, 160, 90], thinking: [154, 146, 130], waiting: [92, 124, 128],
        speaking: [224, 128, 90], muted: [90, 90, 90], idle: [120, 120, 120] }[S.state] || [214, 103, 63];
      for (let k = 3; k >= 0; k--) {
        const r = base * (1 + k * 0.16) + lvl * W * 0.12 * (1 + k * 0.4) + (S.state === 'thinking' ? Math.sin(t / 300 + k) * 6 : 0);
        g.beginPath();
        for (let a = 0; a <= Math.PI * 2 + 0.01; a += Math.PI / 48) {
          const wob = 1 + 0.025 * Math.sin(a * 5 + t / (420 + k * 90)) + lvl * 0.05 * Math.sin(a * 9 - t / 160);
          const x = W / 2 + Math.cos(a) * r * wob, y = H / 2 + Math.sin(a) * r * wob;
          a === 0 ? g.moveTo(x, y) : g.lineTo(x, y);
        }
        g.fillStyle = `rgba(${col[0]},${col[1]},${col[2]},${k === 0 ? 0.9 : 0.12 + 0.05 * (3 - k)})`;
        g.fill();
      }
      S.raf = requestAnimationFrame(loop);
    };
    S.raf = requestAnimationFrame(loop);
  }

  // controls
  document.addEventListener('DOMContentLoaded', () => {});
  $('vc-end').addEventListener('click', close);
  $('vc-wake').addEventListener('click', () => setWake(!S.wake));
  $('vc').addEventListener('click', ev => { if (ev.target.id !== 'vc-orb') return; if (S.ctx && S.ctx.state === 'suspended') { S.ctx.resume().then(() => setState(rest())); return; } if (S.state === 'speaking' || S.state === 'thinking') { interrupt(); setState('listening'); } });
  $('vc-mute').addEventListener('click', e => {
    S.muted = !S.muted; e.target.classList.toggle('active', S.muted); e.target.setAttribute('aria-pressed', S.muted);
    e.target.textContent = S.muted ? 'Unmute' : 'Mute mic';
    if (S.muted && S.speaking) { S.frames = []; S.speaking = false; }
    setState(rest());
  });
  const pttBtn = $('vc-ptt');
  pttBtn.addEventListener('click', () => {
    S.ptt = !S.ptt; pttBtn.classList.toggle('active', S.ptt); pttBtn.setAttribute('aria-pressed', S.ptt);
    $('vc-hint').textContent = S.ptt ? 'Hold the space bar while you talk; let go to send.' :
      'Just talk. She answers as soon as you pause, and you can interrupt her any time by speaking.';
  });
  document.addEventListener('keydown', e => {
    if (!S.on) return;
    if (e.key === 'Escape') close();
    if (e.code === 'Space' && S.ptt && document.activeElement !== $('vc-type-input') && !S.pttDown) {
      e.preventDefault(); S.pttDown = true;
      if (S.state === 'speaking' || S.state === 'thinking') interrupt();
      S.speaking = true; S.frames = S.preroll.slice(); S.preroll = []; S.silenceMs = 0; setState('hearing');
    }
  });
  document.addEventListener('keyup', e => {
    if (S.on && e.code === 'Space' && S.ptt && S.pttDown) { e.preventDefault(); S.pttDown = false; endUtterance(); }
  });
  $('vc-type').addEventListener('submit', e => {
    if (!S.on) return;                        // a page with a box of its own answers it itself
    e.preventDefault();
    const v = $('vc-type-input').value.trim(); if (!v) return;
    $('vc-type-input').value = ''; interrupt(); $('vc-you').textContent = '“' + v + '”';
    send({ text: v });
  });
  return { open, close, _encodeWav: encodeWav, get on() { return S.on; },
    say(text) { interrupt(); $('vc-you').textContent = '“' + text + '”'; send({ text }); } };
})();
