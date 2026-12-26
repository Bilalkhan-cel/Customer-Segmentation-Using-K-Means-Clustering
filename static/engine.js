// Loads the real results and replays the real K-Means run.
const STORY = {
  champions: { name: "Champions", line: "They order often, spend the most, and most bought within the last month.", act: "Look after them: early access, thank-you gifts, a named contact." },
  promising: { name: "Promising", line: "They bought recently, but only a few times so far.", act: "Give them a reason to order again while the shop is fresh in mind." },
  at_risk: { name: "At risk", line: "They used to come back, but have been quiet for about six months.", act: "Win them back with a personal offer before they forget the shop." },
  lost: { name: "Lost", line: "Most ordered just once, typically over a year ago.", act: "Keep it cheap: one reminder email, then move on." },
};

// Why each model version scored what it did, in plain words.
const WHY = [
  "A few giant spenders pulled the centers away, so almost everyone landed in one group.",
  "Days, orders and pounds now count equally, but giant spenders still get groups of their own.",
  "Extreme values can no longer bully the centers. This was the biggest jump.",
  "Most customers are small. The log spreads them out, so all four groups are a useful size.",
];

export const fmt = {
  int: (n) => Math.round(n).toLocaleString("en-GB"),
  gbp: (n) => "£" + Math.round(n).toLocaleString("en-GB"),
  million: (n) => "£" + (n / 1e6).toFixed(1) + " million",
  plural: (n, word) => `${Math.round(n).toLocaleString("en-GB")} ${word}${Math.round(n) === 1 ? "" : "s"}`,
};

export const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
export const easeInOut = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
export const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

// Small repeatable random numbers, so the picture is the same on every visit.
function random(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export async function load() {
  const res = await fetch("model/results.json");
  if (!res.ok) throw new Error("Results did not load");
  const r = await res.json();
  const rnd = random(11);
  const ax = r.axes;
  // Real units (days, orders, pounds) -> the scaled space K-Means works in.
  const place = (axis, v) => (Math.log1p(Math.max(0, v)) - ax[axis].mean) / ax[axis].std;
  const cap = (axis, v) => clamp(v, ax[axis].low, ax[axis].high);

  const people = r.customers.map(([id, recency, frequency, monetary, segment, x, y, z]) => ({
    id, recency, frequency, monetary, segment, features: [x, y, z],
    // Days and orders are whole numbers, so many customers share one spot.
    // For drawing only, nudge them by under half a unit so each can be seen.
    draw: [
      place("recency", cap("recency", recency) + rnd() - 0.5),
      place("frequency", cap("frequency", frequency) + rnd() - 0.5),
      z + (rnd() - 0.5) * 0.06,
    ],
  }));

  // Replay: every customer joins the nearest center, at every recorded round.
  const rounds = r.steps.map((centers) => {
    const group = new Uint8Array(people.length);
    people.forEach((p, i) => {
      let best = Infinity;
      centers.forEach((c, j) => {
        const d = (p.features[0] - c[0]) ** 2 + (p.features[1] - c[1]) ** 2 + (p.features[2] - c[2]) ** 2;
        if (d < best) { best = d; group[i] = j; }
      });
    });
    return { centers, group };
  });
  rounds.forEach((round, n) => {
    round.moved = n === 0 ? people.length : round.group.reduce((s, g, i) => s + (g !== rounds[n - 1].group[i]), 0);
  });

  // Same steps as Preprocessor and KMeans in Python: cap -> log -> scale -> nearest center.
  const predict = (customer) => {
    const point = ["recency", "frequency", "monetary"].map((axis) => place(axis, cap(axis, Number(customer[axis]))));
    const distances = r.segments.map((s) => Math.hypot(...s.center.map((c, n) => c - point[n])));
    return { segment: distances.indexOf(Math.min(...distances)), point };
  };

  return {
    ...r, people, rounds, place, predict,
    segments: r.segments.map((s) => ({ ...s, ...STORY[s.key] })),
    versions: r.versions.map((v, i) => ({ ...v, why: WHY[i], group: Uint8Array.from(r.version_groups[i], Number) })),
    baseline: r.versions[0].always_no_accuracy,
  };
}

// A canvas that stays sharp and calls back whenever its size changes.
export function fitCanvas(canvas, onResize) {
  const view = { w: 0, h: 0, ctx: canvas.getContext("2d") };
  new ResizeObserver(() => {
    const dpr = Math.min(2, devicePixelRatio || 1);
    view.w = canvas.clientWidth;
    view.h = canvas.clientHeight;
    canvas.width = Math.round(view.w * dpr);
    canvas.height = Math.round(view.h * dpr);
    view.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    onResize(view);
  }).observe(canvas);
  return view;
}

export const cssColors = (...names) => {
  const s = getComputedStyle(document.documentElement);
  return names.map((n) => s.getPropertyValue(n).trim());
};

export function showLoadError(el) {
  el.textContent = "The results did not load. Run “python train.py”, then refresh this page.";
  el.hidden = false;
}
