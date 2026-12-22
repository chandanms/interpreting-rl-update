// S1: GSM1k greedy accuracy across RL steps (main split). Data: window.POST_DATA.fig_acc.
// One series (the RL run) in accent, 95% Wilson interval as a 10% ribbon, DPO (step 0) and step 2600 labelled.
(function () {
  const root = document.getElementById("fig_acc");
  const data = window.POST_DATA.fig_acc, P = data.points;
  root.style.maxWidth = "640px";
  const W = 600, H = 300, ml = 46, mr = 70, mt = 16, mb = 42;
  const x0 = 0, x1 = 2600, y0 = 0.40, y1 = 0.65;
  const X = (s) => ml + ((s - x0) / (x1 - x0)) * (W - ml - mr);
  const Y = (a) => mt + (1 - (a - y0) / (y1 - y0)) * (H - mt - mb);
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img",
    "aria-label": "GSM1k accuracy across RL steps" }, root);

  for (let a = 0.40; a <= 0.6501; a += 0.05) {
    el("line", { x1: ml, x2: W - mr, y1: Y(a), y2: Y(a), stroke: "var(--grid)" }, svg);
    el("text", { x: ml - 8, y: Y(a) + 4, "text-anchor": "end", class: "svg-text" }, svg).textContent = `${Math.round(100 * a)}%`;
  }
  for (const s of [0, 400, 800, 1200, 1600, 2000, 2400]) {
    el("text", { x: X(s), y: H - mb + 18, "text-anchor": "middle", class: "svg-text" }, svg).textContent = s === 0 ? "0 (DPO)" : s;
  }
  el("text", { x: (ml + W - mr) / 2, y: H - 6, "text-anchor": "middle", class: "svg-text" }, svg).textContent = "RL step";
  el("line", { x1: ml, x2: W - mr, y1: H - mb, y2: H - mb, stroke: "var(--axis)" }, svg);

  const band = P.map((p) => `${X(p.step)},${Y(p.hi)}`).concat(P.slice().reverse().map((p) => `${X(p.step)},${Y(p.lo)}`));
  el("polygon", { points: band.join(" "), fill: "var(--accent)", opacity: 0.1 }, svg);
  el("polyline", { points: P.map((p) => `${X(p.step)},${Y(p.acc)}`).join(" "), fill: "none", stroke: "var(--accent)",
    "stroke-width": 2, "stroke-linejoin": "round" }, svg);
  for (const p of P) {
    el("circle", { cx: X(p.step), cy: Y(p.acc), r: 6.5, fill: "var(--surface)" }, svg);
    const c = el("circle", { cx: X(p.step), cy: Y(p.acc), r: 4.5, fill: "var(--accent)" }, svg);
    const t = el("circle", { cx: X(p.step), cy: Y(p.acc), r: 12, fill: "transparent" }, svg);
    hover(t, [[p.step === 0 ? "DPO (before RL)" : `RL step ${p.step}`, true],
      [`accuracy ${(100 * p.acc).toFixed(1)}% (95% CI ${(100 * p.lo).toFixed(1)}–${(100 * p.hi).toFixed(1)}%)`],
      [`${data.n_items} problems`]]);
  }
  const a = P[0], b = P[P.length - 1];
  el("text", { x: X(a.step) + 10, y: Y(a.acc) + 16, class: "svg-text" }, svg).textContent = `${(100 * a.acc).toFixed(1)}%`;
  el("text", { x: X(b.step) + 10, y: Y(b.acc) + 4, class: "svg-text-strong" }, svg).textContent = `${(100 * b.acc).toFixed(1)}%`;

  div("caption", root).innerHTML =
    `<b>Figure S1: GSM1k accuracy across RL steps.</b> Greedy accuracy on ${data.n_items} main-split problems, DPO and every ` +
    `200th RL step; band = 95% interval. The grafting experiments re-run the end points in their own harness (46.2% → 58.0%).`;
})();
