// A list that several devices change at the same time, also without a connection. The same rules as core/crdt.py: every
// change has a stamp (time, counter, device), the later stamp wins for each field, and a text that loses against a change
// made without knowing it is kept beside the winner.
class Board {
  constructor(device, rows = [], clock = () => Date.now()) { this.device = device; this.clock = clock; this.t = 0; this.c = 0; this.fields = new Map(); this.merge(rows); }
  static read(s) { const p = String(s).split('-'); return [Number(p[0]), Number(p[1]), p.slice(2).join('-')]; }
  static later(a, b) { const x = Board.read(a), y = Board.read(b); return x[0] - y[0] || x[1] - y[1] || (x[2] < y[2] ? -1 : x[2] > y[2] ? 1 : 0); }
  stamp() { const now = Math.floor(this.clock()); if (now > this.t) { this.t = now; this.c = 0; } else this.c++; return `${this.t}-${this.c}-${this.device}`; }
  set(item, field, value) {
    const k = item + '\n' + field, old = this.fields.get(k), row = { item, field, value, stamp: this.stamp(), on: old ? old.stamp : '' };
    this.fields.set(k, row);
    return row;
  }
  merge(rows) {
    let n = 0;
    for (const r of rows) {
      const k = r.item + '\n' + r.field, s = Board.read(r.stamp);
      if (s[0] > this.t || (s[0] === this.t && s[1] > this.c)) { this.t = s[0]; this.c = s[1]; }
      const old = this.fields.get(k);
      if (!old) { this.fields.set(k, { ...r }); n++; continue; }
      const d = Board.later(r.stamp, old.stamp);
      if (d === 0) { if (r.other && !old.other) { old.other = r.other; n++; } continue; }
      const win = d > 0 ? { ...r } : { ...old }, lose = d > 0 ? old : r;
      if (r.field === 'text' && win.on !== lose.stamp && win.value !== lose.value && Board.read(lose.stamp)[2] !== Board.read(win.stamp)[2] && (!win.on || Board.later(win.on, lose.stamp) < 0))
        win.other = [win.other, lose.value].filter(Boolean).map(String).reduce((a, b) => (Board.order(a, b) >= 0 ? a : b));
      if (d > 0 || win.other !== old.other) { this.fields.set(k, win); n++; }
    }
    return n;
  }
  static order(a, b) {                                          // by code point, as Python compares texts
    const x = [...a], y = [...b];
    for (let i = 0; i < Math.min(x.length, y.length); i++) if (x[i] !== y[i]) return x[i].codePointAt(0) - y[i].codePointAt(0);
    return x.length - y.length;
  }
  seen() { const out = {}; for (const r of this.fields.values()) { const d = Board.read(r.stamp)[2]; if (!out[d] || Board.later(out[d], r.stamp) < 0) out[d] = r.stamp; } return out; }
  since(seen) { return [...this.fields.values()].filter(r => { const d = Board.read(r.stamp)[2]; return !seen[d] || Board.later(seen[d], r.stamp) < 0 || r.other; }); }
  items() {
    const out = new Map();
    for (const r of this.fields.values()) { const d = out.get(r.item) || { id: r.item }; d[r.field] = r.value; if (r.other) d.other = r.other; out.set(r.item, d); }
    return [...out.values()].filter(d => !d.gone && d.text).sort((a, b) => (a.made || 0) - (b.made || 0) || (a.id < b.id ? -1 : 1));
  }
}
if (typeof module !== 'undefined') module.exports = Board;
