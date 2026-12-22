// Static figure: added to DPO (dose-response) vs reverted in RL. Data: window.POST_DATA.fig_enough.
// Roles: learned neurons = ink, RL's directions = accent, random controls = hollow ink-3.
(function () {
  const root = document.getElementById("fig_enough");
  const data = window.POST_DATA.fig_enough;
  const S = {
    neurons: { color: "var(--ink)", name: "learned neuron sets" },
    random_neurons: { color: "var(--ink-3)", name: "random neuron sets", hollow: true },
    directions: { color: "var(--accent)", name: "RL's directions", diamond: true },
    controls: { color: "var(--ink-3)", name: "direction controls", hollow: true, diamond: true },
  };
  legend(root, [["learned neuron sets", "var(--ink)"], ["random neuron sets", "var(--ink-3)", "hollow"],
    ["RL's directions", "var(--accent)", "diamond"], ["direction controls", "var(--ink-3)", "hollow-diamond"],
    ["95% interval", null, "band"]]);

  const row = div("row", root);
  const W = 470, H = 330, m = { l: 58, r: 14, t: 10, b: 40 };
  const sx = (v) => m.l + v * (W - m.l - m.r);
  const y0 = -0.1, y1 = 1.0;
  const sy = (v) => H - m.b - ((v - y0) / (y1 - y0)) * (H - m.t - m.b);

  function marker(g, x, y, st) {
    const fill = st.hollow ? "var(--surface)" : st.color;
    el("circle", { cx: x, cy: y, r: 6.5, fill: "var(--surface)" }, g);  // ring in the panel color
    if (st.diamond) el("rect", { x: x - 4.2, y: y - 4.2, width: 8.4, height: 8.4, transform: `rotate(45 ${x} ${y})`, fill, stroke: st.color, "stroke-width": 2 }, g);
    else el("circle", { cx: x, cy: y, r: 4.5, fill, stroke: st.color, "stroke-width": 2 }, g);
    el("circle", { cx: x, cy: y, r: 12, fill: "transparent" }, g);
  }

  function chart(parent, side, xLabel, yLabel, labels) {
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", style: `max-width:${W}px`, role: "img", "aria-label": yLabel }, parent);
    for (const v of [0, 0.25, 0.5, 0.75, 1]) {
      el("line", { x1: sx(0), x2: sx(1), y1: sy(v), y2: sy(v), stroke: v === 0 ? "var(--axis)" : "var(--grid)" }, svg);
      el("text", { x: m.l - 8, y: sy(v) + 4, "text-anchor": "end", class: "svg-text" }, svg).textContent = pct(v);
      el("text", { x: sx(v), y: H - m.b + 16, "text-anchor": "middle", class: "svg-text" }, svg).textContent = pct(v);
    }
    el("line", { x1: sx(0), y1: sy(0), x2: sx(1), y2: sy(1), stroke: "var(--axis)", "stroke-dasharray": "3 4" }, svg);
    el("text", { x: sx(0.86), y: sy(0.86) - 8, "text-anchor": "end", class: "svg-text" }, svg).textContent = "proportional";
    el("text", { x: sx(0.5), y: H - 6, "text-anchor": "middle", class: "svg-text" }, svg).textContent = xLabel;
    el("text", { x: 12, y: sy(0.45), "text-anchor": "middle", class: "svg-text", transform: `rotate(-90 12 ${sy(0.45)})` }, svg).textContent = yLabel;

    const series = data[side];
    const clip = (v) => Math.max(y0, Math.min(y1, v));
    for (const [k, pts] of Object.entries(series))   // intervals underneath: thin whiskers
      for (const p of pts)
        el("line", { x1: sx(p.x), x2: sx(p.x), y1: sy(clip(p.ci[1])), y2: sy(clip(p.ci[0])), stroke: S[k].color,
          "stroke-width": 1.25, "stroke-linecap": "round", opacity: 0.45 }, svg);
    for (const [k, pts] of Object.entries(series)) {
      const st = S[k];
      if (side === "add" && pts.length > 1 && k !== "controls")
        el("polyline", { points: pts.map((p) => `${sx(p.x)},${sy(p.y)}`).join(" "), fill: "none", stroke: st.color, "stroke-width": 2,
          "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
    }
    for (const [k, pts] of Object.entries(series)) {
      const st = S[k];
      for (const p of pts) {
        const g = el("g", {}, svg);
        marker(g, sx(p.x), sy(p.y), st);
        hover(g, [[`${pct(p.y)} of the gain`, true], [`${st.name}: ${p.label}`],
          [`${pct(p.x)} of the update (squared norm)`], [`95% interval ${pct(p.ci[0])} to ${pct(p.ci[1])}`]]);
      }
    }
    for (const [k, i, dx, dy, anchor, text, strong] of labels) {
      const p = series[k][i];
      el("text", { x: sx(p.x) + dx, y: sy(p.y) + dy, "text-anchor": anchor, class: strong ? "svg-text-strong" : "svg-text" }, svg).textContent = text;
    }
  }

  const panels = [
    ["1", "Added to DPO", (p) => chart(p, "add", "size of the edit, as a share of the MLP update", "share of RL's gain recovered", [
        ["neurons", 2, -6, -14, "end", "learned 20%"],
        ["neurons", 1, 10, 4, "start", "5%"],
        ["random_neurons", 2, 10, 16, "start", "random 20%"],
        ["directions", 0, 10, 14, "start", "top 16 per matrix"],
        ["directions", 1, 10, -12, "start", "RL's ~110 per matrix", true],
        ["controls", 0, 34, 20, "start", "16 random dimensions"],
        ["controls", 1, 0, 22, "middle", "rest of the update"],
        ["controls", 2, 12, 5, "start", "random directions"],
        ["neurons", 3, 4, 66, "end", "whole MLP update"],
      ])],
    ["2", "Reverted in RL", (p) => chart(p, "revert", "size of the edit, as a share of the whole update", "share of RL's gain lost", [
        ["directions", 0, 12, 4, "start", "RL's directions", true],
        ["controls", 0, 12, 4, "start", "random directions"],
        ["neurons", 0, 12, -6, "start", "learned 20%"],
        ["random_neurons", 0, 12, 14, "start", "random 20%"],
        ["neurons", 1, -12, 4, "end", "all MLP neurons"],
      ])],
  ];
  for (const [num, title, draw] of panels) {
    const p = div("col panel", row);
    p.style.flex = `1 1 ${W - 40}px`;
    p.style.maxWidth = `${W}px`;
    panelHead(p, num, title);
    draw(p);
  }
  div("caption", root).innerHTML =
    `<b>Figure 3: Adding and reverting parts of the RL update.</b> (1) Part of RL's MLP change added to DPO: share of the accuracy gain recovered. ` +
    `(2) Part of the RL model reverted to DPO: share of the gain lost. x = the size of the edit as a share of the update (squared norm). Hollow = controls: random neurons of the same size; random directions with the same size and spectrum as RL's; two other parts of RL's update. Dashed = proportional.`;
})();
