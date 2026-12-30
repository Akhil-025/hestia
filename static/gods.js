/* The gods in ASCII: a turning 3D figure for whoever is at work, each in a colour of its own, with the words of the work circling it.
   Plain canvas text, no WebGL, so the graphics card stays free for the language model.

   const stage = Gods.stage(canvas);
   stage.show('pluto', 'spending report');   stage.mode('thinking');   stage.level(0.4); */
const Gods = (() => {
  const TAU = Math.PI * 2, { sin, cos, abs, hypot, min, max, floor, sqrt, PI } = Math;
  const RAMP = ' .,:;~=+*oxOX#%@', TONES = 5;

  // ---- building shapes: every point is x, y, z, its direction and its brightness -------------------------------------------------
  const cloud = make => { const p = []; make((x, y, z, a, b, c, ink = 1) => p.push(x, y, z, a, b, c, ink)); return new Float32Array(p); };
  const join = (...all) => { const n = all.reduce((s, a) => s + a.length, 0), out = new Float32Array(n); let i = 0; for (const a of all) { out.set(a, i); i += a.length; } return out; };
  // move, scale and turn a finished shape
  const place = (c, { x = 0, y = 0, z = 0, s = 1, rx = 0, ry = 0, rz = 0 }) => {
    const out = new Float32Array(c.length), t = (a, b, d) => { let q = b * cos(rx) - d * sin(rx); d = b * sin(rx) + d * cos(rx); b = q; q = a * cos(ry) + d * sin(ry); d = -a * sin(ry) + d * cos(ry); a = q; q = a * cos(rz) - b * sin(rz); return [q, a * sin(rz) + b * cos(rz), d]; };
    for (let i = 0; i < c.length; i += 7) { const p = t(c[i] * s, c[i + 1] * s, c[i + 2] * s), n = t(c[i + 3], c[i + 4], c[i + 5]); out.set([p[0] + x, p[1] + y, p[2] + z, n[0], n[1], n[2], c[i + 6]], i); }
    return out;
  };
  // a flat outline given depth; ink(x, y) marks what is drawn on its faces
  const cut = (inside, deep, ink = () => 1, step = 0.034) => cloud(add => {
    for (let x = -1.2; x <= 1.2; x += step) for (let y = -1.2; y <= 1.2; y += step) {
      if (!inside(x, y)) continue;
      const k = ink(x, y); add(x, y, deep, 0, 0, 1, k); add(x, y, -deep, 0, 0, -1, k);
      for (const [a, b] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) if (!inside(x + a * step, y + b * step)) for (let z = -deep; z <= deep; z += step) add(x, y, z, a, b, 0);
    }
  });
  // a profile turned around the upright axis: r(h) for h from 0 (bottom) to 1 (top)
  const turn = (r, lo, hi, ink = () => 1, around = 110, rows = 74) => cloud(add => {
    for (let i = 0; i <= rows; i++) {
      const h = i / rows, q = r(h), d = (r(min(1, h + .01)) - r(max(0, h - .01))) / (.02 * (hi - lo)), l = hypot(1, d);
      for (let j = 0; j < around; j++) { const a = j / around * TAU; add(cos(a) * q, lo + (hi - lo) * h, sin(a) * q, cos(a) / l, -d / l, sin(a) / l, ink(a, h)); }
    }
  });
  const ball = (R, ink = () => 1, squash = 1, fine = 1) => turn(h => R * sqrt(max(0, 1 - (2 * h - 1) ** 2)), -R * squash, R * squash, ink, floor(120 * fine), floor(80 * fine));
  const disc = (R, y, up = 1, ink = () => 1) => cloud(add => { for (let q = 0; q <= R; q += .034) for (let j = 0, n = max(6, floor(q * 190)); j < n; j++) { const a = j / n * TAU; add(cos(a) * q, y, sin(a) * q, 0, up, 0, ink(a, q)); } });
  const rod = (a, b, r = .035, ink = 1) => cloud(add => {
    const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], L = hypot(...d) || 1, w = d.map(v => v / L), u = abs(w[1]) < .9 ? [w[2], 0, -w[0]] : [0, -w[2], w[1]], ul = hypot(...u), e = u.map(v => v / ul), f = [w[1] * e[2] - w[2] * e[1], w[2] * e[0] - w[0] * e[2], w[0] * e[1] - w[1] * e[0]];
    for (let i = 0, n = max(2, floor(L / .03)); i <= n; i++) for (let j = 0; j < 9; j++) { const t = j / 9 * TAU, m = [0, 1, 2].map(k => e[k] * cos(t) + f[k] * sin(t)); add(...[0, 1, 2].map(k => a[k] + d[k] * i / n + m[k] * r), ...m, ink); }
  });
  const box = (w, h, d, ink = () => 1, s = .035) => cloud(add => {
    for (let x = -w; x <= w; x += s) for (let y = -h; y <= h; y += s) { add(x, y, d, 0, 0, 1, ink(x, y)); add(x, y, -d, 0, 0, -1, .8); }
    for (let x = -w; x <= w; x += s) for (let z = -d; z <= d; z += s) { add(x, h, z, 0, 1, 0); add(x, -h, z, 0, -1, 0); }
    for (let y = -h; y <= h; y += s) for (let z = -d; z <= d; z += s) { add(w, y, z, 1, 0, 0); add(-w, y, z, -1, 0, 0); }
  });
  const near = (d, w) => abs(d) < w;                                        // a drawn line
  const seg = (x, y, ax, ay, bx, by) => { const t = max(0, min(1, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2))); return hypot(x - ax - (bx - ax) * t, y - ay - (by - ay) * t); };

  const SHAPES = {
    flame: t => cloud(add => {
      // one tall tongue and four around it, each licking in its own time
      const tongue = (cx, cz, tall, wide, phase, rows, around) => { for (let i = 0; i <= rows; i++) { const h = i / rows, b = wide * (sin(PI * (h * .97 + .03) ** .5)) ** .85 * (1 - h * .42), sway = h * h * (.3 * sin(t * 2.7 + phase + h * 3.5) + .13 * sin(t * 5.3 + phase * 2 + h * 7));
        for (let j = 0; j < around; j++) { const a = j / around * TAU, w = 1 + h * (.2 * sin(3 * a + h * 7 - t * 5 + phase) + .12 * sin(5 * a - h * 12 + t * 8)), x = cos(a) * b * w, z = sin(a) * b * w; add(cx * (1 - h * .35) + x + sway, -1.02 + h * tall, cz * (1 - h * .35) + z, cos(a), .3, sin(a), .62 + .62 * (1 - h) ** 1.4); } } };
      tongue(0, 0, 2.15 + .12 * sin(t * 3.1), .5, 0, 66, 92);
      for (let k = 0; k < 4; k++) { const a = k * TAU / 4 + .6; tongue(cos(a) * .4, sin(a) * .4, (k % 2 ? 1.15 : 1.5) + .14 * sin(t * 4 + k * 2), .33, k * 1.9 + 1, 36, 52); }
    }),
    gear: () => { const teeth = a => .83 + .17 * max(-1, min(1, sin(a * 10) * 3)), body = (x, y) => { const d = hypot(x, y), a = Math.atan2(y, x); return d > .27 && d < teeth(a) && !(d > .43 && d < .62 && abs(sin(a * 2.5)) > .42); }; return cut(body, .17, (x, y) => hypot(x, y) > .7 ? .8 : 1); },
    coin: () => { const mark = (x, y) => near(y - .5, .055) && abs(x) < .42 || near(y - .24, .055) && abs(x) < .42 || near(hypot(x + .1, y - .25) - .25, .055) && x > -.1 || near(y, .055) && x > -.4 && x < -.05 || seg(x, y, -.32, 0, .3, -.58) < .06;
      return join(cut((x, y) => hypot(x, y) < 1, .12, (x, y) => mark(x, y) || hypot(x, y) > .87 ? 1.15 : .34)); },
    heart: () => cloud(add => { for (let j = 0; j < 190; j++) { const a = j / 190 * TAU, X = 16 * sin(a) ** 3 / 16.5, Y = (13 * cos(a) - 5 * cos(2 * a) - 2 * cos(3 * a) - cos(4 * a) + 2) / 16.5; for (let k = 0; k <= 28; k++) { const p = k / 28 * PI / 2, s = sin(p), z = .46 * cos(p); add(X * s, Y * s, z, X * s, Y * s, cos(p) + .15); add(X * s, Y * s, -z, X * s, Y * s, -cos(p) - .15); } } }),
    hourglass: () => join(turn(h => .07 + .56 * abs(2 * h - 1) ** .8, -.86, .86, (a, h) => h < .3 || h > .56 && h < .76 ? 1.1 : .32), disc(.76, 1, 1), disc(.76, .9, -1), disc(.76, -1, -1), disc(.76, -.9, 1), turn(() => .76, .9, 1, () => 1, 110, 4), turn(() => .76, -1, -.9, () => 1, 110, 4),
      ...[0, 1, 2].map(i => rod([cos(i / 3 * TAU) * .69, -.9, sin(i / 3 * TAU) * .69], [cos(i / 3 * TAU) * .69, .9, sin(i / 3 * TAU) * .69]))),
    web: () => { const n = 26, at = i => { const y = 1 - 2 * (i + .5) / n, r = sqrt(1 - y * y), a = i * 2.39996; return [cos(a) * r * .98, y * .98, sin(a) * r * .98]; }, P = [...Array(n).keys()].map(at), out = [];
      P.forEach((p, i) => { out.push(place(ball(i % 4 ? .085 : .14, () => 1, 1, .22), { x: p[0], y: p[1], z: p[2] })); P.map((q, j) => [hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]), j]).sort((a, b) => a[0] - b[0]).slice(1, 4).forEach(([, j]) => j > i && out.push(rod(p, P[j], .012, .5))); }); return join(...out, place(ball(.2), {})); },
    book: () => { const leaf = side => cloud(add => { for (let u = 0; u <= 1; u += .028) for (let v = -1; v <= 1; v += .036) { const x = side * u * 1.08, y = .2 * sin(u * PI * .85) + .1 * u, d = .2 * PI * .85 * cos(u * PI * .85) + .1, l = hypot(d, 1), row = floor((v + 1) * 7) % 2 === 0 && u > .14 && u < .9 && abs(v) < .84;
      add(x, y, v * .78, -side * d / l, 1 / l, 0, row ? .3 : 1); add(x, y - .13, v * .78, side * d / l, -1 / l, 0, .8); if (u > .97) for (let k = 0; k < .13; k += .03) add(x, y - k, v * .78, side, 0, 0, .6); if (abs(v) > .97) for (let k = 0; k < .13; k += .03) add(x, y - k, v * .78, 0, 0, v, .6); } });
      return place(join(leaf(1), leaf(-1)), { rx: .95 }); },
    target: () => join(place(cut((x, y) => hypot(x, y) < 1, .07, (x, y) => floor(hypot(x, y) * 4.99) % 2 ? .3 : 1.1), { s: .92 }), rod([.03, .03, .05], [.75, .55, 1.15], .035, 1.2), ...[.3, 1.4, 2.5].map(a => place(cut((x, y) => x > 0 && x < .26 && abs(y) < .03 + .5 * x * (1 - x * 2.6), .01), { x: .68, y: .5, z: 1.02, rz: a, ry: -.4 }))),
    letter: () => cut((x, y) => abs(x) < 1 && abs(y) < .66, .07, (x, y) => near(seg(x, y, -1, .66, 0, -.1), .045) || near(seg(x, y, 1, .66, 0, -.1), .045) || y < .1 && (near(seg(x, y, -1, -.66, -.2, .06), .03) || near(seg(x, y, 1, -.66, .2, .06), .03)) ? 1.15 : .38),
    globe: () => join(ball(.92, (a, h) => { const y = 2 * h - 1; return near(((a / TAU * 12) % 1 + 1) % 1 - .5, .08) || near((y * 3.5 % 1 + 1) % 1 - .5, .1) ? 1.15 : .22; }), ...[cloud(add => { for (let j = 0; j < 260; j++) for (let k = 0; k < 6; k++) { const a = j / 260 * TAU, b = k / 6 * TAU, r = 1.16 + .03 * cos(b); add(cos(a) * r, sin(a) * r * .32, sin(a) * r * .95, cos(a) * cos(b), sin(b), sin(a) * cos(b), .9); } })]),
    eye: () => { const lid = x => .62 * (1 - x * x) ** .9; return join(cut((x, y) => abs(x) < 1 && abs(y) < lid(x) && hypot(x, y) > .4, .07, (x, y) => abs(y) > lid(x) - .1 ? 1.15 : .3), place(ball(.42, () => 1), {}), ...[1, -1].map(s => place(cut((x, y) => hypot(x, y) < .19, .02, () => .12), { z: .4 * s })), ...[1, -1].map(s => cloud(add => { for (let k = -3; k <= 3; k++) for (let q = 0; q < .2; q += .03) { const x = k * .24, b = lid(x); add(x * (1 + q * .6), b + .05 + q, 0, 0, 1, .4 * s); } }))); },
    note: () => { const head = (x, y, a, b) => ((x - a) * .92 + (y - b) * .4) ** 2 / .075 + ((y - b) * .92 - (x - a) * .4) ** 2 / .034 < 1; return cut((x, y) => head(x, y, -.55, -.66) || head(x, y, .53, -.46) || x > -.38 && x < -.26 && y > -.66 && y < .72 || x > .7 && x < .82 && y > -.46 && y < .92 || x > -.38 && x < .82 && y > .52 + (x + .38) * .167 && y < .78 + (x + .38) * .167, .11); },
    cup: () => join(turn(h => h < .05 ? .5 : h < .42 ? .09 + .32 * max(0, .16 - h) * 6 * .5 + (h > .36 ? (h - .36) * 4 : 0) : .33 + .36 * sin(min(1, (h - .42) / .4) * PI / 2) - .07 * max(0, h - .8) * 5, -1, 1, (a, h) => near(h - .78, .025) || near(h - .6, .012) ? .3 : 1), disc(.5, -1, -1), disc(.6, .7, 1, () => .55)),
    wheat: () => { const grain = place(ball(.17, a => near(sin(a), .2) ? .5 : 1, 1.9, .3), {}), out = [rod([0, -1.12, 0], [0, .75, 0], .028)]; for (let i = 0; i < 6; i++) for (let k = 0; k < 4; k++) out.push(place(grain, { s: 1 - i * .055, rz: -.55 * cos(k * PI / 2 + i * .5), rx: .55 * sin(k * PI / 2 + i * .5), x: .2 * cos(k * PI / 2 + i * .5), z: .2 * sin(k * PI / 2 + i * .5), y: -.32 + i * .235 })); out.push(place(grain, { y: 1.02, s: .8 })); for (const s of [1, -1]) out.push(place(cut((x, y) => y > 0 && y < 1 && abs(x) < .1 * sin(PI * y), .012), { y: -1, rz: -s * .75, s: .75 })); return join(...out); },
    boat: () => join(cloud(add => { for (let u = -1; u <= 1; u += .024) for (let k = 0; k <= 26; k++) { const a = PI * k / 26, w = .42 * (1 - u * u * abs(u)), rise = .34 * u * u * abs(u); add(u * 1.08, -.42 + rise - .36 * sin(a) * (1 - .35 * u * u), cos(a) * w, u * .4, -sin(a), cos(a), near((k % 7) - 3, .6) ? .5 : 1); } }), cloud(add => { for (let u = -.9; u <= .9; u += .03) for (let v = -1; v <= 1; v += .09) add(u, -.5, v * .36 * (1 - u * u * abs(u)), 0, 1, 0, .4); }),
      rod([.05, -.5, 0], [.05, 1.08, 0], .03), cloud(add => { for (let y = 0; y <= 1; y += .026) for (let x = 0; x <= 1; x += .03) { const w = (1 - y) * .84, z = .26 * sin(x * PI) * (1 - y * .6); add(.1 + x * w, -.24 + y * 1.22, z, -.3, .1, 1, near(((y * 5) % 1) - .5, .06) ? .4 : 1); add(.1 + x * w, -.24 + y * 1.22, z - .02, .3, .1, -1, .8); if (x < .7) { const q = x / .7; add(-.02 - q * (1 - y) * .6, -.2 + y * 1.05, .14 * sin(q * PI), .3, .1, 1, .85); add(-.02 - q * (1 - y) * .6, -.2 + y * 1.05, .14 * sin(q * PI) - .02, -.3, .1, -1, .7); } } })),
    house: () => { const roof = (x, y) => y < 1.02 - abs(x) * .86, wall = (x, y) => abs(x) < .78 && y > -.86 && roof(x, y), eave = (x, y) => abs(x) < 1 && roof(x, y) && y > .9 - abs(x) * .86; return cut((x, y) => wall(x, y) || eave(x, y) || x > .4 && x < .6 && y > 0 && y < .86, .5, (x, y) => eave(x, y) ? 1.1 : abs(x) < .16 && y < -.2 ? .18 : abs(abs(x) - .47) < .17 && near(y + .2, .19) ? (near(abs(x) - .47, .025) || near(y + .2, .025) ? .3 : 1.25) : .55, .04); },
    laptop: () => join(place(box(1, .64, .035, (x, y) => abs(x) > .92 || abs(y) > .57 ? .9 : near((y * 6.5 % 1 + 1) % 1 - .5, .16) && x < -.75 + abs(sin(floor(y * 6.5) * 2.3)) * 1.4 && x > -.82 ? 1.2 : .16), { y: .3, z: -.5, rx: -.2 }), place(box(1, .56, .04, (x, y) => abs(x) < .86 && y > -.12 && y < .46 ? (near((x * 6.2 % 1 + 1) % 1 - .5, .36) && near((y * 7.5 % 1 + 1) % 1 - .5, .34) ? 1 : .25) : abs(x) < .24 && y < -.2 && y > -.47 ? .45 : .8), { rx: -PI / 2, y: -.4, z: .06 })),
    shield: () => { const w = y => y > .1 ? .86 : .86 * sqrt(max(0, 1 - ((.1 - y) / 1.18) ** 2)), inside = (x, y) => abs(x) < w(y) && y > -1.08 && y < .86 + .12 * cos(x * PI / .86); const c = cut(inside, .1, (x, y) => !inside(x * 1.13, y * 1.13 - .02) ? 1.1 : hypot(x, y - .22) < .17 || abs(x) < .07 + max(0, .1 - y) * .1 && y < .2 && y > -.34 ? .08 : .62); for (let i = 0; i < c.length; i += 7) { c[i + 2] += .24 * (1 - c[i] * c[i]); c[i + 3] += c[i] * .55 * Math.sign(c[i + 5]); } return c; },
    tower: () => { const r = h => h < .1 ? .72 : h < .18 ? .6 : h < .7 ? .46 - .08 * sin((h - .18) / .52 * PI) : h < .78 ? .6 : .6; return join(turn(r, -1, .72, (a, h) => near(h - .1, .012) || near(h - .7, .012) ? .4 : 1), disc(.72, -1, -1), disc(.6, .72, 1, () => .5), cloud(add => { for (let j = 0; j < 132; j++) { const a = j / 132 * TAU; if (sin(a * 6) < -.1) continue; for (let y = .72; y <= 1; y += .032) { add(cos(a) * .6, y, sin(a) * .6, cos(a), 0, sin(a)); add(cos(a) * .42, y, sin(a) * .42, -cos(a), 0, -sin(a), .7); } for (let q = .42; q <= .6; q += .03) add(cos(a) * q, 1, sin(a) * q, 0, 1, 0); } })); },
    pen: () => place(join(cut((x, y) => abs(x) < .02 + .42 * sin(PI * max(0, min(1, (y + .5) / 1.62)) ** .8) && y > -.5 && y < 1.12 && !(near(((y * 5 - abs(x) * 6) % 1 + 1) % 1 - .5, .06) && abs(x) > .14 && x > 0), .025, (x, y) => near(x, .028) ? 1.2 : near(((y * 11 - abs(x) * 9) % 1 + 1) % 1 - .5, .14) ? .35 : .95), rod([0, -1.12, 0], [0, -.42, 0], .032, 1.2), turn(h => .012 + .05 * h, -1.2, -.95, () => 1.2, 20, 10)), { rz: -.5 }),
    orb: t => join(ball(.78, (a, h) => { const s = sin(a * 3 + h * 9 - t * 1.6) * sin(h * 7 + t + a); return s > .35 ? 1.2 : s > 0 ? .5 : .16; }), turn(h => .72 - .26 * sin(h * PI), -1.12, -.7, () => .9, 90, 14), disc(.72, -1.12, -1)),
    key: () => cut((x, y) => { const d = hypot(x, y - .62); return d < .42 && d > .22 || near(x, .085) && y < .24 && y > -1.08 || x > 0 && x < .42 && (near(y + .94, .09) || near(y + .62, .09)) || near(x, .19) && near(y - .14, .05) || hypot(x, y - 1.1) < .11 || hypot(x - .48, y - .62) < .1 || hypot(x + .48, y - .62) < .1; }, .085),
  };

  // ---- what each symbol does while its god is at work: moves a point (x, y, z) at time t --------------------------------------------
  const spinXY = (x, y, z, a) => [x * cos(a) - y * sin(a), x * sin(a) + y * cos(a), z];
  const ACT = {
    gear: (x, y, z, t) => spinXY(x, y, z, -t * 1.8),
    coin: (x, y, z, t) => [x * cos(t * 3.5) + z * sin(t * 3.5), y + .12 * abs(sin(t * 3.5)), z * cos(t * 3.5) - x * sin(t * 3.5)],
    heart: (x, y, z, t) => { const k = 1 + .14 * max(0, sin(t * 7)) ** 6 + .08 * max(0, sin(t * 7 - 1.1)) ** 6; return [x * k, y * k, z * k]; },
    hourglass: (x, y, z, t) => { const u = min(1, (t % 3) / .7); return spinXY(x, y, z, PI * u * u * (3 - 2 * u)); },
    web: (x, y, z, t) => { const k = 1 + .13 * sin(hypot(x, y, z) * 7 - t * 6); return [x * k, y * k, z * k]; },
    book: (x, y, z, t) => [x, y + abs(x) * .28 * sin(t * 3 - abs(x) * 2), z],
    target: (x, y, z, t) => { if (z < .09) return [x, y, z]; const u = 1 - min(1, (t % 1.6) / .35); return [x + u * 1.1, y + u * .8, z + u * 1.3]; },
    letter: (x, y, z, t) => { const p = spinXY(x, y, z, .14 * sin(t * 3)); return [p[0] + .32 * sin(t * 2.2), p[1] + .16 * sin(t * 4.4), z]; },
    globe: (x, y, z, t) => [x * cos(t * 1.6) + z * sin(t * 1.6), y, z * cos(t * 1.6) - x * sin(t * 1.6)],
    eye: (x, y, z, t) => { const u = t % 2.6; return [x, u < .3 ? y * (1 - .93 * sin(u / .3 * PI)) : y, z]; },
    note: (x, y, z, t) => [x, y + .16 * sin(t * 6 - x * 3), z],
    cup: (x, y, z, t) => spinXY(x, y, z, .55 * max(0, sin(t * 2))),
    wheat: (x, y, z, t) => [x + .11 * (y + 1.1) ** 2 * sin(t * 2.4), y, z],
    boat: (x, y, z, t) => { const p = spinXY(x, y, z, .16 * sin(t * 2)); return [p[0], p[1] + .11 * sin(t * 4), z]; },
    house: (x, y, z, t) => [x * (1 + .05 * sin(t * 6 - y * 4)), y, z],
    laptop: (x, y, z, t) => [x, y < -.3 ? y - .07 * max(0, sin(t * 13 + x * 11 + z * 17)) : y, z],
    shield: (x, y, z, t) => { const k = 1 + .2 * max(0, sin(t * 4)) ** 8; return [x * k, y * k, z * k]; },
    tower: (x, y, z, t) => [x + (y > .6 ? .09 : .03) * sin(t * 24) * max(0, sin(t * 2.5)), y, z],
    pen: (x, y, z, t) => [x + .34 * sin(t * 3), y + .07 * abs(sin(t * 12)), z],
    key: (x, y, z, t) => { const a = 1.2 * max(0, sin(t * 2.6)); return [x * cos(a) + z * sin(a), y, z * cos(a) - x * sin(a)]; },
  };

  // ---- who is who ----------------------------------------------------------------------------------------------------------------
  const WHO = {
    hestia: ['Hestia', '#ff9d4d', 'flame', 'the hearth'], hephaestus: ['Hephaestus', '#ff6238', 'gear', 'engineering and code'], pluto: ['Pluto', '#f5cb45', 'coin', 'money'], apollo: ['Apollo', '#ff7590', 'heart', 'health'],
    chronos: ['Chronos', '#93b9ff', 'hourglass', 'time and reminders'], mnemosyne: ['Mnemosyne', '#b99cff', 'web', 'memory'], athena: ['Athena', '#a3d8ee', 'book', 'papers and study'], artemis: ['Artemis', '#8fe36c', 'target', 'habits and goals'],
    hermes: ['Hermes', '#54c6ff', 'letter', 'mail and calendar'], prometheus: ['Prometheus', '#2fe3c3', 'globe', 'the web'], iris: ['Iris', '#ff92ec', 'eye', 'photos and sight'], orpheus: ['Orpheus', '#cb84ff', 'note', 'music and making'],
    dionysus: ['Dionysus', '#ec5c94', 'cup', 'fun and parties'], demeter: ['Demeter', '#d6d650', 'wheat', 'food'], charon: ['Charon', '#8297ff', 'boat', 'travel'], aeolus: ['Aeolus', '#c2f0ff', 'house', 'the house'],
    tethys: ['Tethys', '#4da5ff', 'laptop', 'this computer'], soteria: ['Soteria', '#5fe69d', 'shield', 'protection'], ares: ['Ares', '#ff5050', 'tower', 'decisions'], metis: ['Metis', '#ece5d2', 'pen', 'writing'],
    oracle: ['Oracle', '#a9aeff', 'orb', 'foresight'], hecate: ['Hecate', '#d9b8ff', 'key', 'who does what'],
  };
  const known = god => { const g = String(god || '').toLowerCase(); return WHO[g] ? g : 'hestia'; };
  const made = {};
  const points = (shape, t) => SHAPES[shape].length ? SHAPES[shape](t) : made[shape] || (made[shape] = SHAPES[shape](0));
  const tint = (hex, k) => { const n = parseInt(hex.slice(1), 16), c = [n >> 16, n >> 8 & 255, n & 255].map(v => Math.round(k <= 1 ? v * k : v + (255 - v) * (k - 1))); return `rgb(${c})`; };
  const still = () => document.documentElement.hasAttribute('data-reduce-motion') || matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ---- the stage -----------------------------------------------------------------------------------------------------------------
  function stage(canvas, { rows = 58, fps = 24 } = {}) {
    const g = canvas.getContext('2d');
    let W = 0, H = 0, cw = 7, ch = 12, z, glyph, tone, z2, glyph2, tone2, hash;
    let god = 'hestia', before = null, since = -9, words = '', mode = 'idle', want = 0, lvl = 0, spin = 0, t = 0, last = 0, raf = 0, dead = false, dirty = true;

    function fit() {
      const r = canvas.getBoundingClientRect(), d = min(2, devicePixelRatio || 1); if (!r.width || !r.height) return;
      canvas.width = Math.round(r.width * d); canvas.height = Math.round(r.height * d);
      ch = max(7 * d, canvas.height / rows); g.font = `${ch * 1.02}px "DM Mono", ui-monospace, "Cascadia Mono", Consolas, "DejaVu Sans Mono", monospace`; g.textBaseline = 'top';
      cw = g.measureText('MMMMMMMMMM').width / 10; W = floor(canvas.width / cw); H = floor(canvas.height / ch);
      const n = W * H; z = new Float32Array(n); z2 = new Float32Array(n); glyph = new Uint16Array(n); glyph2 = new Uint16Array(n); tone = new Uint8Array(n); tone2 = new Uint8Array(n); hash = new Float32Array(n).map((_, i) => { const s = sin(i * 12.9898) * 43758.5453; return s - floor(s); }); dirty = true;
    }

    function cast(who, Z, G, T, angle, size) {
      Z.fill(-99); G.fill(32); T.fill(0);
      const act = (mode === 'working' || mode === 'thinking') && !still() && ACT[WHO[who][2]], p = points(WHO[who][2], t), c = cos(angle), s = sin(angle), ct = cos(.3), st = sin(.3), unit = min(W * cw * .39, H * ch * .345) * size, wide = unit / cw > 27, cx = canvas.width / 2 / cw, cy = canvas.height / 2 / ch, ux = unit / cw, uy = unit / ch;
      for (let i = 0; i < p.length; i += 7) {
        const m = act ? act(p[i], p[i + 1], p[i + 2], t) : null, X = m ? m[0] : p[i], Y = m ? m[1] : p[i + 1], Z0 = m ? m[2] : p[i + 2];
        const x = X * c + Z0 * s, z0 = -X * s + Z0 * c, y = Y * ct - z0 * st, zz = Y * st + z0 * ct, f = 4 / (4 - zz), a = Math.round(cx + x * f * ux), b = Math.round(cy - y * f * uy);
        if (a < 0 || a >= W || b < 0 || b >= H) continue;
        const q = b * W + a; if (zz <= Z[q]) continue;
        const nx = p[i + 3] * c + p[i + 5] * s, n0 = -p[i + 3] * s + p[i + 5] * c, ny = p[i + 4] * ct - n0 * st, nz = p[i + 4] * st + n0 * ct, l = (.2 + .8 * max(0, (nx * -.3 + ny * .36 + nz * .88) / (hypot(nx, ny, nz) || 1)) ** .75) * p[i + 6];
        Z[q] = zz; G[q] = RAMP.charCodeAt(min(15, 1 + floor(l * 14))); T[q] = min(TONES - 1, floor(l * TONES * .98));
        if (wide && a + 1 < W && zz - .05 > Z[q + 1]) { Z[q + 1] = zz - .05; G[q + 1] = G[q]; T[q + 1] = T[q]; }        // closes the gaps in a large figure
      }
      return { ux, uy, cx, cy };
    }

    // the work circles the figure: "pluto . spending report ."
    function ring(m, Z, G, T) {
      const busy = words && (mode === 'working' || mode === 'thinking'), ear = mode === 'listening' || mode === 'hearing';
      if (!busy && !ear) return;
      const R = 1.52, tilt = .34, n = ear ? 150 : max(64, Math.round(TAU * R * m.ux / 1.5)), text = busy ? `${WHO[god][0]} / ${words} / `.toUpperCase() : '', reps = busy ? max(1, floor(n / text.length)) : 0, gap = busy ? n / reps / text.length : 0;
      for (let i = 0; i < (ear ? n : reps * text.length); i++) {
        const a = (ear ? i / n : i * gap / n) * TAU - t * (ear ? .25 : .5), wave = ear ? (.05 + lvl * .55) * sin(a * 9 + t * 7) * sin(a * 2 - t) : 0, x = cos(a) * R, z0 = sin(a) * R, y = wave - z0 * tilt, f = 4 / (4 - z0 * .95), px = Math.round(m.cx + x * f * m.ux), py = Math.round(m.cy - y * f * m.uy);
        if (px < 0 || px >= W || py < 0 || py >= H) continue;
        const q = py * W + px; if (z0 < Z[q]) continue;
        const ch0 = ear ? (lvl > .15 ? 111 : 46) : text.charCodeAt((reps * text.length - 1 - i) % text.length); if (ch0 === 32) continue;
        Z[q] = z0; G[q] = ch0; T[q] = z0 > .5 ? TONES - 1 : z0 > -.4 ? 2 : 1;
      }
    }

    function paint() {
      const q = min(1, (t - since) / .6), size = 1 + (mode === 'speaking' ? lvl * .2 : 0) + (god === 'apollo' ? .07 * max(0, sin(t * 5)) ** 4 : 0), swing = ['gear', 'coin', 'heart', 'letter', 'eye', 'note', 'shield', 'key', 'book', 'laptop', 'target', 'house', 'pen'].includes(WHO[god][2]), angle = swing ? sin(spin * .8) * .62 : spin;
      const m = cast(god, z, glyph, tone, angle, size * (.82 + .18 * q));
      if (before && q < 1) { cast(before, z2, glyph2, tone2, spin, 1 + q * .25); for (let i = 0; i < glyph.length; i++) if (hash[i] > q) { glyph[i] = glyph2[i]; tone[i] = tone2[i]; z[i] = z2[i]; } } else before = null;
      ring(m, z, glyph, tone);
      const dim = mode === 'off' ? .45 : mode === 'idle' || mode === 'waiting' || mode === 'muted' ? .78 : 1, col = WHO[god][1];
      g.clearRect(0, 0, canvas.width, canvas.height);
      for (let k = 0; k < TONES; k++) {
        g.fillStyle = tint(col, dim * [.4, .6, .82, 1, 1.4][k]);
        for (let b = 0; b < H; b++) { let from = -1, run = ''; for (let a = 0; a <= W; a++) { const i = b * W + a, on = a < W && glyph[i] !== 32 && tone[i] === k; if (on) { if (from < 0) from = a; run += String.fromCharCode(glyph[i]); } else if (from >= 0) { g.fillText(run, from * cw, b * ch); from = -1; run = ''; } } }
      }
    }

    function loop(now) {
      if (dead) return;
      raf = requestAnimationFrame(loop);
      const calm = still();
      if (document.hidden || now - last < (calm ? 1000 : 1000 / fps)) { if (!(calm && dirty)) return; }
      const dt = min(.1, (now - last) / 1000 || 0); last = now; if (!W) fit(); if (!W || !canvas.clientWidth) return;                 // not shown: no work
      if (calm) { if (!dirty) return; since = -9; } else { t += dt; spin += dt * ({ thinking: 1.5, working: 1.1, speaking: .7, listening: .45, hearing: .6 }[mode] || .3); }
      lvl += (want - lvl) * .35; dirty = false; paint();
    }
    const eye = new ResizeObserver(fit); eye.observe(canvas); fit(); if (document.fonts && document.fonts.load) document.fonts.load('16px "DM Mono"').then(fit, () => {}); raf = requestAnimationFrame(loop);
    return {
      show(who, doing = '') { who = known(who); if (who !== god) { before = god; god = who; since = t; } words = String(doing || '').slice(0, 60); dirty = true; },
      mode(m) { if (m !== mode) { mode = m; dirty = true; } }, level(v) { want = max(0, min(1, v || 0)); },
      get god() { return god; }, stop() { dead = true; cancelAnimationFrame(raf); eye.disconnect(); },
    };
  }
  return { stage, WHO, known, shapes: Object.keys(SHAPES), count: shape => points(shape, 0).length / 7 };
})();
if (typeof module !== 'undefined') module.exports = Gods;
