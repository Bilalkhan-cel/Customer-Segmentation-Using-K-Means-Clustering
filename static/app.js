import { load, fitCanvas, fmt, reducedMotion, cssColors, clamp, easeInOut, showLoadError } from "/static/engine.js";

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const [foam, plankton, ...colors] = cssColors("--foam", "--plankton", "--c0", "--c1", "--c2", "--c3");
const NEUTRAL = 4, palette = [...colors, plankton];

let data;
try { data = await load(); } catch (e) { showLoadError($("#error")); throw e; }
await document.fonts.ready;
const { people, rounds, segments, versions } = data;
const N = people.length, lastRound = rounds.length - 1;

// Space: right = bought recently, up = spent more, toward you = orders more often.
const toSpace = ([recency, frequency, money]) => [-recency - 0.25, money - 0.1, frequency - 0.7];
const pos = new Float32Array(N * 3);
people.forEach((p, i) => pos.set(toSpace(p.draw), i * 3));
const richest = Math.max(...people.map((p) => p.monetary));
const moneySize = Float32Array.from(people, (p) => Math.max(0.9, 46 * Math.sqrt(p.monetary / richest))); // area = pounds
const PLAIN = 2.4;

// ---------- Words ----------
$("#groups").innerHTML = segments.map((s, j) => `<section id="${s.key}" class="group" data-view="group" data-n="${j}"><div>
  <h2><i style="background:${colors[j]}"></i>${s.name}</h2><p>${s.line}</p>
  <dl><dt>of customers</dt><dd>${s.customers_pct.toFixed(1)}%</dd><dt>${s.median.frequency === 1 ? "order" : "orders"} each</dt><dd>${fmt.int(s.median.frequency)}</dd><dt>spent each</dt><dd>${fmt.gbp(s.median.monetary)}</dd></dl>
  <p class="act"><b>What to do:</b> ${s.act}</p></div></section>`).join("");
$("#money-title").textContent = `${fmt.million(segments[0].revenue)} of ${fmt.million(data.dataset.revenue)} came from one group`;
$("#champ-share").textContent = segments[0].customers_pct + "%";
$("#models").innerHTML = versions.map((v, n) => `<section class="model" data-view="model" data-n="${n}"><div>
  <h2>Version ${n + 1}: ${v.change}</h2><p class="score">${v.accuracy}%</p>
  <p>${v.why} Its biggest group holds ${v.largest_pct}% of customers.</p>
  ${n === 0 ? `<p class="quiet">Accuracy: using only its groups, how often does the model guess who will buy again in the next 90 days? Always guessing “no” gets ${data.baseline}%.</p>` : n === versions.length - 1 ? '<p class="quiet">This is the final model, the one used on this page.</p>' : ""}</div></section>`).join("");
$("#names").innerHTML = segments.map((s) => `<span>${s.name}</span>`).join("");
const names = $$("#names span");

// ---------- The lights, drawn by the graphics card ----------
const VERTEX = `
attribute vec3 place;
attribute vec3 tint;
attribute vec3 look;     // size, dim, flash
uniform vec4 turn;       // cos yaw, sin yaw, cos pitch, sin pitch
uniform vec3 at;         // what the camera looks at
uniform vec3 lens;       // middle of the picture (pixels), scale
uniform vec3 screen;     // width, height, pixel ratio
uniform vec3 wake;       // pointer x, y, strength
uniform float solid;
varying vec3 color;
varying float alpha;
void main() {
  vec3 p = place - at;
  float x = p.x * turn.x + p.z * turn.y;
  float z = p.z * turn.x - p.x * turn.y;
  float y = p.y * turn.z - z * turn.w;
  float near = 9.0 / max(2.0, 9.0 - (z * turn.z + p.y * turn.w));
  vec2 spot = lens.xy + vec2(x, -y) * near * lens.z;
  // The wake: lights near the moving pointer drift aside and flare up.
  vec2 away = spot - wake.xy;
  float far = length(away);
  float stir = max(0.0, 1.0 - far / 120.0) * wake.z;
  spot += away / max(far, 1.0) * stir * 20.0;
  float lit = look.z + stir;
  gl_Position = vec4(spot.x / screen.x * 2.0 - 1.0, 1.0 - spot.y / screen.y * 2.0, 0.0, 1.0);
  gl_PointSize = look.x * near * (1.0 + lit * 1.1) * 4.0 * screen.z;
  color = mix(tint, vec3(1.0), min(lit * 0.3, 0.45));
  float depth = 0.3 + clamp((near - 0.62) * 1.5, 0.25, 1.0) * 0.6;
  alpha = clamp(mix(depth, 0.72, solid) * look.y + lit * 0.3, 0.0, 1.0);
}`;
const FRAGMENT = `
precision mediump float;
varying vec3 color;
varying float alpha;
void main() {
  float d = length(gl_PointCoord - 0.5) * 2.0;
  // A solid middle keeps the color true; only the edge glows.
  float light = (1.0 - smoothstep(0.36, 0.46, d)) + 0.4 * (1.0 - smoothstep(0.36, 1.0, d)) * step(0.36, d);
  float a = min(light, 1.0) * alpha;
  gl_FragColor = vec4(color * a, a);
}`;
const gl = $("#lights").getContext("webgl", { antialias: false });
if (!gl) { $("#error").textContent = "This page needs WebGL. Turn on hardware acceleration in your browser settings, then reload."; $("#error").hidden = false; throw new Error("no WebGL"); }
const program = gl.createProgram();
for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source); gl.compileShader(shader); gl.attachShader(program, shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
}
gl.linkProgram(program); gl.useProgram(program);
gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
const uniform = Object.fromEntries(["turn", "at", "lens", "screen", "wake", "solid"].map((n) => [n, gl.getUniformLocation(program, n)]));
const tint = new Float32Array(N * 3), look3 = new Float32Array(N * 3);
const rgb = palette.map((hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255));
const sender = (name, values) => {
  const buffer = gl.createBuffer(), where = gl.getAttribLocation(program, name);
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.bufferData(gl.ARRAY_BUFFER, values, gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(where); gl.vertexAttribPointer(where, 3, gl.FLOAT, false, 0, 0);
  return () => { gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.bufferSubData(gl.ARRAY_BUFFER, 0, values); };
};
sender("place", pos);
const sendTint = sender("tint", tint), sendLook = sender("look", look3);

// ---------- What each part of the page shows ----------
const centerOf = (j) => toSpace(segments[j].center);
let found = null; // the customer typed into the form: { segment, spot }
const VIEWS = {
  start: () => ({ yaw: 0.5, pitch: 0.18, zoom: 1.12, sway: 0.5 }),
  axes: () => ({ yaw: -0.42, pitch: 0.24, zoom: 0.92, axes: 1 }),
  sort: (n, p) => ({ yaw: -0.5 + p * 0.75, pitch: 0.16, zoom: 1.02, centers: 1, round: clamp(p * 1.04, 0, 1) * lastRound }),
  group: (n, p) => ({ yaw: [0.35, -0.5, 0.25, -0.35][n] + p * 0.3, pitch: 0.14, zoom: 1.42, at: centerOf(n).map((v) => v * 0.72), focus: n }),
  money: (n, p) => ({ yaw: 0.1 + p * 0.25, pitch: 0.16, zoom: 0.84, at: [0.45, 0.45, 0], money: 1 }),
  try: (n, p) => (found ? { yaw: 0.15 + p * 0.2, pitch: 0.14, zoom: 1.3, at: found.spot.map((v) => v * 0.6), focus: found.segment, marker: 1 } : { yaw: 0.1 + p * 0.2, pitch: 0.16, zoom: 1.02 }),
  model: (n, p) => ({ yaw: -0.35 + (n + p) * 0.22, pitch: 0.16, zoom: 1.04, version: n }),
};
const groupsFor = (v) => (v.round !== undefined ? rounds[round].group : v.version !== undefined ? versions[v.version].group : v.focus !== undefined || v.money || v.final ? rounds[lastRound].group : null);

const sections = $$("section[data-view]").map((el) => ({ el, text: el.firstElementChild, view: el.dataset.view, n: +el.dataset.n || 0, shown: -1 }));
let want = VIEWS.start(), round = 0, shown = "start 0";
function measure() { sections.forEach((s) => { s.top = s.el.offsetTop; s.height = s.el.offsetHeight; }); }

// Decide what the scene should be for a scroll position. Only sets goals; frame() eases to them.
function look(y) {
  const s = sections.find((x) => x.top + x.height - y > innerHeight * 0.55) || sections.at(-1);
  const progress = clamp((y - s.top) / Math.max(1, s.height - innerHeight), 0, 1);
  want = VIEWS[s.view](s.n, progress);
  if (s.view === "try") want.final = 1;
  if (s.view === "sort") showRound(Math.floor(want.round));
  const key = s.view === "sort" ? `sort ${round}` : `${s.view} ${s.n}`;
  if (key === shown) return;
  // Round to round, a light here and there. Anything bigger washes across the sea like a wave.
  recolor(key.startsWith("sort") && shown.startsWith("sort") ? 0 : 1);
  shown = key;
  const here = { axes: "#customers", sort: "#sorting", group: "#champions", money: "#money", try: "#try", model: "#models" }[s.view];
  $$(".jump a").forEach((a) => (a.getAttribute("href") === here ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current")));
}

function showRound(n) {
  if (n === round && $("#round-text").textContent) return;
  round = n;
  $("#round-title").textContent = n === 0 ? "Four centers drop in" : n === lastRound ? "Nobody moves. Done." : `Round ${n}`;
  $("#round-text").textContent = n === 0 ? "They start at random customers. Every light takes the color of its nearest center."
    : n === lastRound ? `After ${n} rounds, every light is already with its nearest center, so K-Means stops.`
    : `Each center drifts to the middle of its group. ${fmt.plural(rounds[n].moved, "customer")} just switched to a closer center.`;
}

// ---------- Each light's color, brightness and flash ----------
const group = new Uint8Array(N).fill(NEUTRAL), next = new Uint8Array(N).fill(NEUTRAL);
const wait = new Float32Array(N), heat = new Float32Array(N), flash = new Float32Array(N), dim = new Float32Array(N).fill(1);
for (let i = 0; i < N; i++) tint.set(rgb[NEUTRAL], i * 3);

function recolor(wave) {
  const source = groupsFor(want);
  for (let i = 0; i < N; i++) {
    const g = source ? source[i] : NEUTRAL;
    if (g === next[i]) continue;
    next[i] = g;
    const noise = (i * 0.618034) % 1;
    wait[i] = reducedMotion.matches ? 0 : wave ? (pos[i * 3] + 2) * 0.14 + noise * 0.22 : noise * 0.2;
  }
}

// ---------- Smooth movement ----------
// A spring with no bounce: it starts gently, ends gently, and can change its
// mind halfway without a jerk. The formula is exact, so frame rate does not matter.
const springs = {};
function spring(name, goal, speed, dt) {
  const s = (springs[name] ??= { x: goal, v: 0 });
  if (reducedMotion.matches) { s.x = goal; s.v = 0; return goal; }
  const gap = s.x - goal, fade = Math.exp(-speed * dt), push = (s.v + speed * gap) * dt;
  s.x = goal + (gap + push) * fade;
  s.v = (s.v - speed * push) * fade;
  return s.x;
}
Object.assign(springs, { yaw: { x: 1.1, v: 0 }, zoom: { x: 0.75, v: 0 } }); // the opening drift
const cam = {}, glow = [1, 1, 1, 1, 1];
const pointer = { x: 0, y: 0, power: 0 };
let running = false, last = 0, clock = 0, seen = -1;
let quality = 1, slow = 0;

function wake() {
  if (running || document.hidden) return;
  running = true; last = performance.now(); requestAnimationFrame(frame);
}

function frame(t) {
  const gap = Math.max(0.001, (t - last) / 1000), dt = Math.min(gap, 0.1), still = reducedMotion.matches;
  last = t; clock += dt;
  if (trip) travel(t);
  const y = trip && !trip.run ? trip.to : scrollY; // when jumping, aim straight at the destination
  if (y !== seen) { seen = y; look(y); }
  fadeText(still);

  const at = want.at || [0, 0, 0], pace = 3.6;
  const sway = still ? 0 : Math.sin(clock * 0.16);
  cam.yaw = spring("yaw", want.yaw, pace, dt) + sway * spring("sway", want.sway || 0.1, 2, dt);
  for (const [key, goal] of [["pitch", want.pitch], ["zoom", want.zoom], ["x", at[0]], ["y", at[1]], ["z", at[2]]]) cam[key] = spring(key, goal, pace, dt);
  for (const key of ["axes", "centers", "money", "marker"]) cam[key] = spring(key, want[key] || 0, 4.5, dt);
  cam.round = clamp(spring("round", want.round ?? (springs.round?.x || 0), 7, dt), 0, lastRound);
  for (let g = 0; g < 5; g++) glow[g] = spring("glow" + g, want.focus === undefined || want.focus === g ? 1 : 0.13, 4, dt);
  cam.px = spring("px", pointer.x, 14, dt); cam.py = spring("py", pointer.y, 14, dt);
  pointer.power *= Math.exp(-dt * 1.3);
  cam.wake = spring("wake", pointer.power, 8, dt);

  draw(dt, still);
  watchSpeed(gap);
  running = !document.hidden && !(still && !trip);
  if (running) requestAnimationFrame(frame);
}

// On a slow computer, lower the sharpness of the lights a little instead of stuttering.
function watchSpeed(gap) {
  if (gap > 0.2) return; // the tab was in the background
  slow = clamp(slow + (gap > 0.024 ? 1 : -0.5), 0, 40);
  if (slow === 40 && quality > 0.5) { quality *= 0.8; slow = 0; }
}

// Text fades as its section arrives and leaves, instead of sliding hard off the edge.
function fadeText(still) {
  const h = innerHeight, y = scrollY;
  sections.forEach((s, i) => {
    const arrive = (y - s.top) / h, leave = (y - s.top - s.height + h) / h;
    let o = still ? 1 : Math.min(i ? clamp((arrive + 0.5) / 0.4, 0, 1) : 1, i === sections.length - 1 ? 1 : clamp(1 - leave / 0.22, 0, 1));
    o = Math.round(o * 100) / 100;
    if (o === s.shown) return;
    s.shown = o; s.text.style.opacity = o; s.text.style.visibility = o ? "visible" : "hidden";
  });
}

// ---------- Going somewhere: arrow keys and the menu ----------
let trip = null;
const middle = (s) => s.top + (s.height - innerHeight) / 2;
const stops = () => sections.flatMap((s) => (s.view === "sort" ? [s.top + 2, s.top + s.height - innerHeight] : s.view === "start" ? [0] : [middle(s)]));
function go(to, run) {
  to = Math.round(to);
  if (reducedMotion.matches) { scrollTo(0, to); wake(); return; }
  const far = Math.abs(to - scrollY) / innerHeight;
  trip = { from: scrollY, to, run, start: performance.now(), ms: run ? 15000 * clamp(far / 5, 0.2, 1) : clamp(900 + far * 160, 900, 1800) };
  wake();
}
function travel(t) {
  const p = clamp((t - trip.start) / trip.ms, 0, 1);
  // While K-Means runs, keep a steady pace; otherwise ease in and out.
  scrollTo(0, trip.from + (trip.to - trip.from) * (trip.run ? p : easeInOut(p)));
  if (p === 1) trip = null;
}
function step(direction) {
  const y = trip ? trip.to : scrollY, all = stops();
  const to = direction > 0 ? all.find((s) => s > y + 8) : all.findLast((s) => s < y - 8);
  if (to === undefined) return;
  const sort = sections.find((s) => s.view === "sort");
  const insideSort = y >= sort.top && to > sort.top + 8 && to <= sort.top + sort.height - innerHeight + 1;
  go(to, direction > 0 && insideSort);
}
for (const type of ["wheel", "touchstart"]) addEventListener(type, () => { trip = null; }, { passive: true });
addEventListener("keydown", (e) => {
  if (e.target.matches("input")) return;
  if (e.key === "ArrowRight" || e.key === "PageDown") { e.preventDefault(); step(1); }
  else if (e.key === "ArrowLeft" || e.key === "PageUp") { e.preventDefault(); step(-1); }
  else if (["ArrowUp", "ArrowDown", "Home", "End", " "].includes(e.key)) trip = null;
});
document.addEventListener("click", (e) => {
  const link = e.target.closest('a[href^="#"]');
  if (!link) return;
  e.preventDefault();
  visit(link.getAttribute("href"));
});
function visit(hash, instant) {
  const id = hash === "#models" ? sections.find((s) => s.view === "model") : sections.find((s) => "#" + s.el.id === hash);
  if (!id) return;
  const to = id.view === "sort" ? id.top + 2 : middle(id);
  if (instant) scrollTo(0, to); else { history.replaceState(null, "", hash); go(to); }
}

// ---------- Try a customer ----------
$("#try form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const form = e.target, answer = $("#answer"), button = form.querySelector("button");
  button.disabled = true;
  try {
    const res = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(Object.fromEntries(new FormData(form))) });
    const reply = await res.json();
    if (!res.ok) throw new Error(reply.error);
    const j = segments.findIndex((s) => s.key === reply.segment), s = segments[j];
    found = { segment: j, spot: toSpace(reply.point) };
    answer.innerHTML = `<b><i style="background:${colors[j]}"></i>${s.name}</b> ${s.act}`;
    // The new light dives in from the front.
    if (!cam.marker || cam.marker < 0.3) ["mx", "my", "mz"].forEach((k, n) => { springs[k] = { x: [0.5, -2.6, 4][n], v: 0 }; });
    seen = -1;
    go(middle(sections.find((x) => x.view === "try"))); // keep the form and the answer in view
  } catch (error) {
    answer.textContent = error instanceof TypeError ? "No answer from the server. Check that app.py is running, then try again." : error.message;
  }
  button.disabled = false;
});

// ---------- Drawing ----------
let cy, sy, cp, sp, scale, ox, oy;
function aim() {
  const { w, h } = view, wide = w > 820;
  cy = Math.cos(cam.yaw); sy = Math.sin(cam.yaw); cp = Math.cos(cam.pitch); sp = Math.sin(cam.pitch);
  scale = Math.min(wide ? w * 0.62 : w, h * 0.98) * 0.185 * cam.zoom;
  ox = wide ? w * 0.695 : w * 0.5; oy = wide ? h * 0.51 : h * 0.31;
}
function project(x, y, z) {
  x -= cam.x; y -= cam.y; z -= cam.z;
  const x1 = x * cy + z * sy, z1 = z * cy - x * sy, y1 = y * cp - z1 * sp, s = 9 / Math.max(2, 9 - (z1 * cp + y * sp));
  return [ox + x1 * s * scale, oy - y1 * s * scale];
}

function draw(dt, still) {
  const { ctx, w, h } = view;
  aim();
  const unit = clamp(scale / 110, 0.55, 1.5), money = cam.money;
  const blend = still ? 1 : 1 - Math.exp(-dt * 5), cool = Math.exp(-dt * 2.4), rise = still ? 0 : 1 - Math.exp(-dt * 11);
  for (let i = 0; i < N; i++) {
    if (next[i] !== group[i] && (wait[i] -= dt) <= 0) { group[i] = next[i]; heat[i] = 0.9; }
    const c = rgb[group[i]], at = i * 3;
    tint[at] += (c[0] - tint[at]) * blend; tint[at + 1] += (c[1] - tint[at + 1]) * blend; tint[at + 2] += (c[2] - tint[at + 2]) * blend;
    heat[i] *= cool;
    flash[i] += (heat[i] - flash[i]) * rise;
    dim[i] += (glow[group[i]] - dim[i]) * (still ? 1 : blend);
    look3[at] = (PLAIN + (moneySize[i] - PLAIN) * money) * unit;
    look3[at + 1] = dim[i];
    look3[at + 2] = flash[i];
  }
  sendTint(); sendLook();
  const canvas = gl.canvas, dpr = Math.min(2, devicePixelRatio || 1) * quality, cw = Math.round(w * dpr), ch = Math.round(h * dpr);
  if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; gl.viewport(0, 0, cw, ch); }
  gl.uniform4f(uniform.turn, cy, sy, cp, sp);
  gl.uniform3f(uniform.at, cam.x, cam.y, cam.z);
  gl.uniform3f(uniform.lens, ox, oy, scale);
  gl.uniform3f(uniform.screen, w, h, dpr);
  gl.uniform3f(uniform.wake, cam.px, cam.py, cam.wake);
  gl.uniform1f(uniform.solid, money);
  gl.clear(gl.COLOR_BUFFER_BIT);
  gl.drawArrays(gl.POINTS, 0, N);

  ctx.clearRect(0, 0, w + 2, h + 2); // a little extra, for screens with fractional pixels
  if (cam.axes > 0.01) drawAxes(ctx);
  if (cam.centers > 0.01) drawCenters(ctx);
  if (found && cam.marker > 0.01) drawMarker(ctx, dt);
  names.forEach((el, j) => {
    const o = want.focus === j && !want.marker ? clamp((glow[j] - glow[(j + 1) % 4]) * 1.6 - 0.4, 0, 1) : 0;
    el.style.opacity = o;
    if (!o) return;
    const [x, y] = project(...centerOf(j));
    el.style.transform = `translate(${x}px, ${y}px) translate(-50%, -50%)`;
  });
}

function drawAxes(ctx) {
  const base = toSpace([data.place("recency", 726), -1.05, -2.35]);
  const ends = [[2.45, base[1], base[2], "Bought recently"], [base[0], 2.7, base[2], "Spent more"], [base[0], base[1], 1.5, "Ordered often"]];
  ctx.globalAlpha = clamp(cam.axes, 0, 1); ctx.strokeStyle = ctx.fillStyle = foam; ctx.lineWidth = 2; ctx.font = '600 19px "Jost"'; ctx.textAlign = "center";
  ends.forEach(([x, y, z, label], n) => {
    const [ax, ay] = project(...base), [bx, by] = project(x, y, z);
    const gx = ax + (bx - ax) * cam.axes, gy = ay + (by - ay) * cam.axes, half = ctx.measureText(label).width / 2;
    ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(gx, gy); ctx.stroke();
    ctx.beginPath(); ctx.arc(gx, gy, 5, 0, 6.2832); ctx.fill();
    ctx.fillText(label, clamp(gx, half + 8, view.w - half - 12), gy + (n === 1 ? -14 : 28));
  });
  ctx.globalAlpha = 1;
}

function ring(ctx, x, y, r, color) {
  ctx.beginPath(); ctx.arc(x, y, r, 0, 6.2832); ctx.fillStyle = "#04202e"; ctx.fill(); ctx.strokeStyle = foam; ctx.lineWidth = 3; ctx.stroke();
  ctx.beginPath(); ctx.arc(x, y, r * 0.56, 0, 6.2832); ctx.fillStyle = color; ctx.fill();
}

function drawCenters(ctx) {
  const whole = Math.floor(cam.round), part = cam.round - whole;
  ctx.globalAlpha = clamp(cam.centers, 0, 1); ctx.lineJoin = ctx.lineCap = "round";
  segments.forEach((_, j) => {
    const a = toSpace(rounds[whole].centers[j]), b = toSpace(rounds[Math.min(whole + 1, lastRound)].centers[j]);
    const [x, y] = project(...a.map((v, n) => v + (b[n] - v) * part));
    // The path each center has swum so far
    ctx.beginPath();
    for (let n = 0; n <= whole; n++) ctx[n ? "lineTo" : "moveTo"](...project(...toSpace(rounds[n].centers[j])));
    ctx.lineTo(x, y);
    ctx.strokeStyle = "rgb(4 32 46 / .55)"; ctx.lineWidth = 9; ctx.stroke(); ctx.strokeStyle = foam; ctx.lineWidth = 3; ctx.stroke();
    ring(ctx, x, y, 15, colors[j]);
  });
  ctx.globalAlpha = 1;
}

function drawMarker(ctx, dt) {
  const [x, y] = project(...["mx", "my", "mz"].map((k, n) => spring(k, found.spot[n], 2.6, dt)));
  ctx.globalAlpha = clamp(cam.marker, 0, 1);
  ring(ctx, x, y, 17, colors[found.segment]);
  ctx.font = '600 20px "Jost"'; ctx.textAlign = "center"; ctx.lineWidth = 6; ctx.strokeStyle = "#04202e"; ctx.fillStyle = foam;
  ctx.strokeText("Your customer", x, y - 30); ctx.fillText("Your customer", x, y - 30);
  ctx.globalAlpha = 1;
}

// ---------- Start ----------
showRound(0);
measure();
const view = fitCanvas($("#sea"), () => { measure(); seen = -1; if (running) return; wake(); });
history.scrollRestoration = "manual";
if (location.hash) visit(location.hash, true);
addEventListener("scroll", wake, { passive: true });
addEventListener("pointermove", (e) => {
  if (reducedMotion.matches || e.pointerType === "touch") return;
  if (pointer.power < 0.01 && cam.wake < 0.01) ["px", "py"].forEach((k, n) => { springs[k] = { x: n ? e.clientY : e.clientX, v: 0 }; });
  const moved = Math.hypot(e.clientX - pointer.x, e.clientY - pointer.y);
  pointer.x = e.clientX; pointer.y = e.clientY;
  pointer.power = Math.min(1, pointer.power + Math.min(moved, 60) / 160);
}, { passive: true });
document.addEventListener("visibilitychange", wake);
