/* The hearth of the voice screen: a fire that shows what Hestia is doing. Embers while she waits for her name, a steady flame while she
   listens, leaning into your voice; drawn tight and turning while she thinks; flaring with her words while she speaks. WebGL 2; without
   it create() gives null and the page draws its plain circle. */
const Hearth = (() => {
  const LOOK = {              // height, width, speed, turn, coolness (0 orange, 1 blue heart), dimness
    waiting: [0.2, 0.34, 0.45, 0.0, 0.0, 0.45], listening: [0.62, 0.8, 0.8, 0.0, 0.0, 0.0], hearing: [0.74, 0.95, 1.1, 0.0, 0.0, 0.0],
    thinking: [0.8, 0.46, 1.5, 1.0, 0.75, 0.0], speaking: [0.82, 0.95, 1.25, 0.0, 0.0, 0.0], muted: [0.1, 0.22, 0.2, 0.0, 0.0, 0.75], idle: [0.12, 0.25, 0.25, 0.0, 0.0, 0.6],
  };
  const VERT = '#version 300 es\nin vec2 p; out vec2 v; void main(){ v = p; gl_Position = vec4(p, 0., 1.); }';
  const FRAG = `#version 300 es
  precision highp float; in vec2 v; out vec4 o;
  uniform float t, lvl; uniform float H, W, turn, cool, dim, travel;
  float hash(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
  float noise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }
  float fbm(vec2 p){ float s = 0., a = .5; for (int i = 0; i < 5; i++) { s += a * noise(p); p = p * 2.03 + 17.; a *= .5; } return s; }
  void main(){
    vec2 q = vec2(v.x * 1.1, (v.y + .74) / 1.6);                       // q.y is 0 at the coals and 1 at the top
    float up = clamp(q.y, 0., 1.2), high = H * (1. + .3 * lvl);
    float coil = turn * sin(q.y * 13. - travel * 3.2) * .13 * smoothstep(.02, .35, q.y);
    float sway = (fbm(vec2(q.y * 1.7 - travel * .9, travel * .23)) - .5) * (.55 + lvl * .5) * up * (1. - .75 * turn);
    float x = q.x - coil - sway;
    float n = fbm(vec2(x * 3.4, q.y * 2.6 - travel * 1.5)), n2 = fbm(vec2(x * 7.5 + 9., q.y * 5. - travel * 2.6));
    float r = up / max(high, .02);
    float body = W * .5 * pow(max(0., 1. - r * .86), .72) * (.55 + .45 * smoothstep(-.02, .2, q.y));
    float tongues = (n - .46) * 1.05 * (.25 + r) + (n2 - .48) * .4 * r;
    float d = body + tongues * W * .62 - abs(x);
    float flame = smoothstep(0., .2, d) * smoothstep(-.03, .05, q.y) * smoothstep(1.16, .72, r + (n - .5) * .5);
    float heart = smoothstep(.06, .42, d + .1 * (1. - r)) * max(0., 1. - .55 * r);
    vec3 deep = mix(vec3(.62, .13, .05), vec3(.10, .17, .42), cool), mid = mix(vec3(.95, .42, .12), vec3(.86, .43, .20), cool), hot = mix(vec3(1., .84, .50), vec3(1., .90, .72), cool);
    vec3 c = mix(mix(deep, mid, smoothstep(.05, .6, flame)), hot, heart * (.7 + .45 * lvl));
    float bed = smoothstep(.055, .0, abs(q.y + .012 + .05 * q.x * q.x) - .02) * smoothstep(.62, .4, abs(q.x));      // the coals
    float crack = fbm(vec2(q.x * 11., q.y * 16. + 4.)), breath = .65 + .35 * sin(travel * 1.3 + crack * 9.);
    float ember = bed * smoothstep(.36, .72, crack) * breath;
    vec3 coal = vec3(.13, .075, .055) * bed + mix(vec3(.85, .24, .06), vec3(1., .62, .24), smoothstep(.55, .75, crack)) * ember * 1.25;
    float sparks = 0.;
    for (int i = 0; i < 9; i++) {
      float k = float(i), life = fract(travel * (.10 + .05 * hash(vec2(k, 2.))) + hash(vec2(k, 7.)));
      vec2 at = vec2((hash(vec2(k, 3.)) - .5) * .5 + .12 * sin(life * 7. + k), life * (.45 + H * .65));
      sparks += smoothstep(.011, .0, length((q - at) * vec2(1., 1.45))) * (1. - life) * smoothstep(0., .12, life);
    }
    float glow = exp(-3.6 * length(vec2(q.x, (q.y - high * .32) * .95))) * (.16 + .3 * H + .22 * lvl);
    float a = clamp(max(max(flame, bed), glow) + sparks, 0., 1.);
    vec3 light = c * flame + coal * (1. - flame * .8) + mix(vec3(.9, .38, .12), vec3(.45, .38, .5), cool) * glow * (1. - flame) + vec3(1., .72, .36) * sparks;
    float grey = dot(light, vec3(.33)); light = mix(light, vec3(grey) * .8, dim * .7);
    light = min(light, vec3(1.)); a = max(a, max(light.r, max(light.g, light.b)));      // premultiplied: never brighter than solid
    o = vec4(light, a) * smoothstep(1., .55, length(v * vec2(1., .93)));
  }`;
  function create(canvas) {
    let gl = null;
    try { gl = canvas.getContext('webgl2', { alpha: true, premultipliedAlpha: true, antialias: false, powerPreference: 'low-power' }); } catch (_) { /* none */ }
    if (!gl) return null;
    const part = (kind, src) => { const s = gl.createShader(kind); gl.shaderSource(s, src); gl.compileShader(s); return s; };
    const prog = gl.createProgram();
    gl.attachShader(prog, part(gl.VERTEX_SHADER, VERT)); gl.attachShader(prog, part(gl.FRAGMENT_SHADER, FRAG)); gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {          // this canvas can't go back to 2d, so give the page a fresh one
      console.warn('Hearth:', gl.getProgramInfoLog(prog)); const fresh = canvas.cloneNode(); canvas.replaceWith(fresh); return null;
    }
    gl.useProgram(prog);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    const p = gl.getAttribLocation(prog, 'p'); gl.enableVertexAttribArray(p); gl.vertexAttribPointer(p, 2, gl.FLOAT, false, 0, 0);
    const u = Object.fromEntries(['t', 'lvl', 'H', 'W', 'turn', 'cool', 'dim', 'travel'].map(n => [n, gl.getUniformLocation(prog, n)]));
    const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let now = LOOK.idle.slice(), last = 0, travel = 3, level = 0;
    return {
      draw(state, lvl, ms) {
        const dt = Math.min(0.1, last ? (ms - last) / 1000 : 0.016), to = LOOK[state] || LOOK.listening, k = 1 - Math.exp(-dt * 3.2);
        last = ms; now = now.map((x, i) => x + (to[i] - x) * k);
        level += (Math.max(0, Math.min(1, lvl)) - level) * (1 - Math.exp(-dt * (lvl > level ? 18 : 6)));
        travel += dt * now[2] * (1 + level * 0.8) * (calm ? 0.12 : 1);
        gl.viewport(0, 0, canvas.width, canvas.height);
        gl.uniform1f(u.t, ms / 1000); gl.uniform1f(u.lvl, calm ? level * 0.3 : level); gl.uniform1f(u.travel, travel);
        ['H', 'W'].forEach((n, i) => gl.uniform1f(u[n], now[i]));
        gl.uniform1f(u.turn, calm ? 0 : now[3]); gl.uniform1f(u.cool, now[4]); gl.uniform1f(u.dim, now[5]);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      },
    };
  }
  return { create, states: Object.keys(LOOK) };
})();
