// Draws the game of the party room for three kinds of viewers: a player's phone, the host, and the big screen.
// It shows only what the server sent; a player's secret never reaches another page.
const Party = (() => {
  const h = (tag, p = {}, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(p)) if (v !== undefined && v !== null && v !== false) k.startsWith('on') ? e.addEventListener(k.slice(2), v) : k in e && k !== 'list' && typeof v !== 'object' && k !== 'role' ? (e[k] = v) : e.setAttribute(k, v);
    e.append(...kids.flat().filter(x => x !== null && x !== undefined && x !== false));
    return e;
  };
  const INKS = ['#1f3b3d', '#a63f28', '#2f7a4d', '#2b62b5', '#e0a21b', '#ffffff'];

  function make(o) {                                           // o: role, act(body), root {head, live, pad, form}
    let last = '', strokes = [], canvas = -1, ink = 0, marked = new Set(), ticketOf = '', shown = false, secretOf = '', end = 0, span = 0, timer = '';
    const { head, live, padBox, form } = o.root, pad = h('canvas', { id: 'pad', width: 1000, height: 1000 }), g2 = pad.getContext('2d');
    pad.setAttribute('role', 'img'); pad.setAttribute('aria-label', 'The drawing');
    const act = async b => { try { await o.act(b); } catch (e) { o.fail(e.message); } };
    const input = h('input', { maxLength: 110, autocomplete: 'off', autocapitalize: 'off', spellcheck: false });
    const send = h('button', { className: 'main', type: 'submit' }, 'Send');
    form.append(input, send);
    form.onsubmit = e => { e.preventDefault(); const t = input.value.trim(); if (!t) return; act({ text: t }); if (form.dataset.kind === 'guess') input.value = ''; };

    // -- drawing --
    const line = (s, from = 2) => { g2.strokeStyle = INKS[s[0]] || INKS[0]; g2.lineWidth = s[1]; g2.lineCap = g2.lineJoin = 'round'; g2.beginPath(); g2.moveTo(s[from], s[from + 1]); if (s.length === from + 2) g2.lineTo(s[from] + .1, s[from + 1]); for (let i = from + 2; i < s.length; i += 2) g2.lineTo(s[i], s[i + 1]); g2.stroke(); };
    const wipe = () => { g2.fillStyle = '#fff'; g2.fillRect(0, 0, 1000, 1000); };
    let now = null, mine = false;
    const at = e => { const r = pad.getBoundingClientRect(), z = Math.min(r.width, r.height), c = v => Math.max(0, Math.min(1000, Math.round(v))); return [c((e.clientX - r.left - (r.width - z) / 2) / z * 1000), c((e.clientY - r.top - (r.height - z) / 2) / z * 1000)]; };
    pad.onpointerdown = e => { if (!mine) return; e.preventDefault(); pad.setPointerCapture(e.pointerId); now = [ink, INKS[ink] === '#ffffff' ? 60 : 12, ...at(e)]; line(now); };
    pad.onpointermove = e => { if (!now) return; const p = at(e), n = now.length; if (Math.hypot(p[0] - now[n - 2], p[1] - now[n - 1]) < 5) return; now.push(...p); line(now, n - 2); if (now.length > 1100) up(); };
    const up = () => { if (!now) return; if (now.length === 4) now.push(now[2], now[3]); if (now.length >= 5) act({ line: now }); now = null; };
    pad.onpointerup = pad.onpointercancel = up;
    const inks = h('div', { className: 'inks' }, INKS.map((c, i) => { const b = h('button', { type: 'button', 'aria-label': ['Dark', 'Red', 'Green', 'Blue', 'Yellow', 'Rubber'][i], 'aria-pressed': String(!i), onclick: () => { ink = i; [...inks.children].slice(0, 6).forEach((x, k) => x.setAttribute('aria-pressed', String(k === i))); } }); b.style.background = c; return b; }), h('button', { type: 'button', className: 'wipe', onclick: () => act({ wipe: true }) }, 'Start again'));
    function picture(g) {
      const on = Boolean(g && g.strokes);
      if (!on) { padBox.replaceChildren(); canvas = -1; strokes = []; mine = false; return; }
      if (!pad.isConnected) { padBox.append(pad, inks); wipe(); }
      mine = Boolean(g.paint); inks.hidden = !mine;
      if (g.canvas !== canvas) { canvas = g.canvas; strokes = []; wipe(); now = null; }
      const from = g.from || 0;
      if (from > strokes.length) return;
      g.strokes.slice(strokes.length - from).forEach(s => { strokes.push(s); line(s); });
    }

    // -- parts --
    const letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';
    const options = g => h('div', { className: 'opts' }, g.options.map((t, i) => {
      const done = g.phase === 'answer', off = o.role !== 'player' || done || g.own === i || (g.key === 'quiz' || g.key === 'tune') && g.mine !== null && g.mine !== undefined;
      return h(o.role === 'player' ? 'button' : 'div', { type: 'button', disabled: off, className: [g.mine === i ? 'mine' : '', done && g.right !== undefined && g.right !== i ? 'wrong' : ''].join(' ').trim(), onclick: () => act({ choice: i }) },
        h('b', {}, letters[i]), h('span', {}, t, g.by ? h('em', {}, ' (' + g.by[i] + ')') : null), done && g.right === i ? h('em', {}, 'right') : null, g.own === i && !done ? h('em', {}, 'yours') : null, g.counts ? h('em', {}, String(g.counts[i])) : null);
    }));
    const people = (g, s) => h('div', { className: 'who' }, s.players.filter(p => (!g.among || g.among.includes(p.id)) && (g.key !== 'impostor' || p.id !== s.me.id)).map(p => h('button', { type: 'button', className: g.mine === p.id ? 'mine' : '', 'aria-pressed': String(g.mine === p.id), onclick: () => act({ player: p.id }) }, p.name + (p.id === s.me.id ? ' (me)' : ''))));
    const table = (rows, me, unit) => h('ol', { className: 'table' }, rows.map(r => h('li', { className: r.id && r.id === me ? 'me' : '' }, h('span', {}, r.name), h('b', {}, String(r.points ?? r.votes) + (unit || '')))));
    function secret(g) {
      const k = g.key + g.round + g.secret;
      if (secretOf !== k) { secretOf = k; shown = false; }
      return shown ? h('div', { className: 'secret' }, g.secret, h('div', { className: 'acts' }, h('button', { type: 'button', onclick: () => { shown = false; last = ''; draw(cur); } }, 'Hide'))) : h('button', { type: 'button', className: 'secret cover', onclick: () => { shown = true; last = ''; draw(cur); } }, 'Tap to see your secret. Let nobody look.');
    }
    function ticket(g) {
      const id = JSON.stringify(g.ticket);
      if (id !== ticketOf) { ticketOf = id; marked = new Set(); }
      return h('div', { className: 'tick' }, g.ticket.flat().map(n => n ? h('button', { type: 'button', className: marked.has(n) ? 'on' : '', 'aria-pressed': String(marked.has(n)), onclick: e => { marked.has(n) ? marked.delete(n) : marked.add(n); e.currentTarget.className = marked.has(n) ? 'on' : ''; e.currentTarget.setAttribute('aria-pressed', String(marked.has(n))); } }, String(n)) : h('i', { 'aria-hidden': 'true' })));
    }
    const ready = { ready: 'Get ready', talk: 'Talk', vote: 'Vote', roles: 'Your role', night: 'Night', day: 'Day', result: 'The vote', end: 'The end' };

    let cur = null;
    function draw(s) {
      cur = s;
      const g = s.game, p = o.role === 'player';
      end = g && g.left !== null ? performance.now() + g.left * 1000 : 0;
      const t = g ? g.key + g.phase + g.round : '';
      if (t !== timer) { timer = t; span = g && g.left || 0; if (form.dataset.for !== t) { form.dataset.for = t; input.value = ''; } }
      picture(g);
      const kind = p && g ? g.write && g.phase === 'write' ? 'write' : g.guess ? 'guess' : '' : '';
      form.hidden = !kind; form.dataset.kind = kind;
      input.placeholder = kind === 'write' ? 'It means ...' : 'What is it?'; input.setAttribute('aria-label', input.placeholder);
      const { left, strokes: _s, from: _f, ...rest } = g || {}, sig = JSON.stringify([g && rest, g ? 0 : s.players, s.me, g && s.players.map(x => x.id)]);
      if (sig === last) return;
      const moved = t !== live.dataset.t; last = sig; live.dataset.t = t;
      head.replaceChildren(...(g ? [h('span', { className: 'muted' }, g.title + (g.of && g.phase !== 'end' ? `, ${g.round} of ${g.of}` : '') + (ready[g.phase] ? `: ${ready[g.phase].toLowerCase()}` : ''))] : []));
      const out = [];
      if (!g) { live.replaceChildren(...(o.lobby ? o.lobby(s, h, table) : [])); return; }
      if (g.phase === 'end' && !g.question) out.push(h('p', { className: 'big' }, g.scores.length && g.scores[0].points ? `${g.scores.filter(x => x.points === g.scores[0].points).map(x => x.name).join(' and ')} ${g.scores.filter(x => x.points === g.scores[0].points).length > 1 ? 'win' : 'wins'}!` : 'That was it!'));
      if (g.secret && p) out.push(secret(g));
      if (g.question) out.push(h('p', { className: 'big' }, g.question));
      if (g.ask) out.push(h('p', {}, g.ask));
      if (g.hint) out.push(h('p', { className: 'hint' }, g.hint));
      if (g.order && g.order.length && g.key !== 'buzzer' && g.phase === 'talk') out.push(h('p', {}, g.order.join(', then ')));
      if (g.options && g.phase !== 'write') out.push(options(g));
      if (g.pick && p) out.push(people(g, s));
      if (g.film !== undefined && p) out.push(...(g.film ? [h('div', { className: 'film pop' }, h('p', { className: 'big' }, g.film.title), h('p', { className: 'muted' }, `${g.film.year}, ${g.film.kind}`)), h('div', { className: 'pair' }, h('button', { type: 'button', onclick: () => act({ film: g.film.id, yes: false }) }, 'No'), h('button', { type: 'button', className: 'main', onclick: () => act({ film: g.film.id, yes: true }) }, 'Yes'))] : [h('p', {}, 'You have seen them all. The others are still choosing.')]));
      if (g.key === 'buzzer' && p) out.push(h('button', { type: 'button', id: 'buzz', disabled: !g.buzz, onpointerdown: () => { if (navigator.vibrate) navigator.vibrate(60); act({ buzz: true }); }, onkeydown: e => { if (e.key === 'Enter' || e.key === ' ') act({ buzz: true }); } }, g.first ? 'You!' : g.buzz ? 'Buzz' : 'Wait'));
      if (g.key === 'buzzer' && g.order.length > 1) out.push(h('p', { className: 'muted' }, 'Then: ' + g.order.slice(1).join(', ')));
      if (g.acting && p) out.push(h('div', { className: 'pair' }, h('button', { type: 'button', onclick: () => act({ skip: true }) }, 'Skip'), h('button', { type: 'button', className: 'main', onclick: () => act({ got: true }) }, 'Guessed!')));
      if (g.teams) out.push(h('ul', { className: 'table' }, g.teams.map(x => h('li', {}, h('span', {}, `${x.name}: ${x.who}`), h('b', {}, String(x.points))))));
      if (g.ticket && p) out.push(ticket(g));
      if (g.prizes) {
        if (p) out.push(h('div', { className: 'who' }, g.prizes.map(x => h('button', { type: 'button', disabled: Boolean(x.who) || g.phase !== 'call' || !g.ticket, onclick: () => act({ claim: x.key }) }, x.who ? `${x.title}: ${x.who}` : x.title))));
        else { const c = new Set(g.called); out.push(h('div', { className: 'nums' }, Array.from({ length: 90 }, (_, i) => h('span', { className: i + 1 === g.called[g.called.length - 1] ? 'now' : c.has(i + 1) ? 'on' : '' }, String(i + 1)))), h('p', {}, g.prizes.map(x => `${x.title}: ${x.who || 'open'}`).join(' · '))); }
      }
      if (g.said && g.said.length) out.push(h('p', { className: 'said', 'aria-live': 'polite' }, g.said.slice(p ? -3 : -6).flatMap((x, i) => [i ? ' · ' : '', h('span', { className: x.hit ? 'hit' : '' }, `${x.name}: ${x.text}`)])));
      if (g.result) out.push(table(g.result));
      if (g.note) out.push(h('p', {}, g.note));
      if (g.gone && g.gone.length && g.phase !== 'end') out.push(h('p', { className: 'muted' }, `Out: ${g.gone.join(', ')}`));
      if (g.wrote) out.push(h('p', { className: 'muted' }, `Yours: ${g.wrote}. You can still change it.`));
      if (g.answered !== undefined && ['ask', 'write', 'vote'].includes(g.phase) && g.key !== 'match') out.push(h('p', { className: 'muted' }, `${g.answered} of ${s.players.length} have answered`));
      if (p && ['answer', 'end'].includes(g.phase) && g.scores.some(x => x.points)) out.push(table(g.scores.slice(0, 8), s.me && s.me.id));
      live.replaceChildren(...out); live.classList.toggle('pop', false); if (moved) { void live.offsetWidth; live.classList.add('pop'); }
    }
    const bar = o.root.bar, clock = o.root.clock;
    setInterval(() => {
      const left = end ? Math.max(0, (end - performance.now()) / 1000) : 0;
      bar.parentElement.style.visibility = end ? 'visible' : 'hidden';
      bar.style.transform = `scaleX(${span ? Math.min(1, left / span) : 0})`;
      clock.textContent = end ? String(Math.ceil(left)) : '';
    }, 200);
    return { draw, table, h, rest: () => { end = 0; last = ''; }, params: () => canvas >= 0 ? `canvas=${canvas}&lines=${strokes.length}` : '' };
  }
  const awake = () => { if (navigator.wakeLock && document.visibilityState === 'visible') navigator.wakeLock.request('screen').catch(() => {}); };
  document.addEventListener('visibilitychange', awake);
  return { make, h, awake };
})();
