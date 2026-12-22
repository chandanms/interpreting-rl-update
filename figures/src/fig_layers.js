// Layer map: neuron activity in every layer, before and after RL (Goodfire's layer-grid layout). Data:
// window.POST_DATA.fig_layers.
// Rows = layers, columns = a seeded sample of neurons per layer sorted by DPO activity (order fixed across views).
// Views: DPO / step 2600 activity (log scale, per-layer range) and per-neuron change (log2 ratio, diverging, ±0.25 cap)
// for DPO → 2600 and, as a reference, SFT → DPO. Right: median |change| per layer over all 8,192 neurons.
(function () {
  const root = document.getElementById("fig_layers");
  const data = window.POST_DATA.fig_layers;
  const CAP = 0.25;                       // log2 ratio at full colour (≈ ±19%)
  let view = "dpo", pole = "pos";

  // ------------------------------------------------------------------ controls
  const controls = div("controls", root);
  const buttons = {};
  function group(label, items, onPick) {
    const g = div("ctrl-group", controls);
    div("ctrl-label", g, label);
    const seg = div("seg", g);
    for (const [id, text] of items) {
      const b = document.createElement("button");
      b.textContent = text; b.setAttribute("aria-label", `${label}: ${text}`);
      b.onclick = () => onPick(id); seg.appendChild(b); buttons[label + id] = b;
    }
  }
  group("Activity", [["dpo", "DPO"], ["rl", "Step 2600"]], (id) => { view = id; update(); });
  group("Change", [["d_rl", "DPO → step 2600"], ["d_sd", "SFT → DPO (reference)"]], (id) => { view = id; update(); });
  group("Pole", [["pos", "Positive"], ["neg", "Negative"]], (id) => { pole = id; update(); });
  const key = div("legend", root);

  // ------------------------------------------------------------------ grid
  const L = data.poles.pos.length, N = data.n_per_layer;
  const LAB = 34, CW = 2, RH = 20, GAP = 2, GX = LAB + N * CW, BX = GX + 22, BW = 130;
  const W = BX + BW + 10, H = L * (RH + GAP) + 30;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img",
    "aria-label": "Neuron activity per layer, before and after RL" }, root);
  const cells = [];
  for (let l = 0; l < L; l++) {
    const y = l * (RH + GAP);
    if (l % 5 === 0 || l === L - 1) el("text", { x: LAB - 6, y: y + RH / 2 + 4, "text-anchor": "end", class: "svg-text" }, svg).textContent = `L${l}`;
    const row = [];
    for (let j = 0; j < N; j++) row.push(el("rect", { x: LAB + j * CW, y, width: CW + 0.15, height: RH }, svg));
    cells.push(row);
  }
  el("text", { x: LAB + (N * CW) / 2, y: H - 8, "text-anchor": "middle", class: "svg-text" }, svg).textContent =
    `${N} neurons per layer (random sample of 8,192), ordered by DPO activity`;

  // right: median |change| per layer, both pairs (matched)
  const barMax = Math.max(...["pos", "neg"].flatMap((p) => data.poles[p].map((r) => Math.max(r.med_rl, r.med_sd))));
  const toPct = (lr) => 100 * (2 ** lr - 1);
  const bars = [];
  for (let l = 0; l < L; l++) {
    const y = l * (RH + GAP);
    bars.push([el("rect", { x: BX, y: y + 4, height: 5, rx: 1.5, fill: "var(--accent)" }, svg),
      el("rect", { x: BX, y: y + 11, height: 5, rx: 1.5, fill: "var(--ink)" }, svg)]);
    const bh = el("rect", { x: BX, y, width: BW, height: RH, fill: "transparent" }, svg);
    hover(bh, () => { const R = data.poles[pole][l];
      return [[`Layer ${l}, median change per neuron`, true], [`DPO → 2600: ${toPct(R.med_rl).toFixed(1)}%`],
        [`SFT → DPO: ${toPct(R.med_sd).toFixed(1)}%`], [`changed by > 25%: ${(100 * R.big_rl).toFixed(1)}% vs ${(100 * R.big_sd).toFixed(1)}% of neurons`]]; });
  }
  el("line", { x1: BX, x2: BX, y1: 0, y2: L * (RH + GAP), stroke: "var(--axis)" }, svg);
  const bt = el("text", { x: BX + BW / 2, y: H - 8, "text-anchor": "middle", class: "svg-text" }, svg);
  bt.textContent = "median change per neuron";

  // hover: one listener for the grid
  const hit = el("rect", { x: LAB, y: 0, width: N * CW, height: L * (RH + GAP), fill: "transparent" }, svg);
  let order = [];
  hit.addEventListener("pointermove", (ev) => {
    const r = svg.getBoundingClientRect(), sx = W / r.width;
    const x = (ev.clientX - r.left) * sx - LAB, y = (ev.clientY - r.top) * sx;
    const l = Math.min(L - 1, Math.max(0, Math.floor(y / (RH + GAP)))), j = Math.min(N - 1, Math.max(0, Math.floor(x / CW)));
    const R = data.poles[pole][l], i = order[l][j];
    const f = (v) => v.toPrecision(3);
    const ch = (a, b) => { const p = toPct(Math.log2((b + R.e) / (a + R.e))); return `${p >= 0 ? "+" : "−"}${Math.abs(p).toFixed(1)}%`; };
    showTip(ev, [[`Layer ${l} · neuron ${R.n[i]} · ${pole === "pos" ? "positive" : "negative"} pole`, true],
      [`mean activation: SFT ${f(R.sft[i])} · DPO ${f(R.dpo[i])} · step 2600 ${f(R.rl[i])}`],
      [`change: SFT → DPO ${ch(R.sft[i], R.dpo[i])} · DPO → 2600 ${ch(R.dpo[i], R.rl[i])}`]]);
  });
  hit.addEventListener("pointerleave", hideTip);

  // ------------------------------------------------------------------ update
  function update() {
    for (const [k, b] of Object.entries(buttons)) b.setAttribute("aria-pressed", String(k === "Activity" + view || k === "Change" + view || k === "Pole" + pole));
    order = [];
    for (let l = 0; l < L; l++) {
      const R = data.poles[pole][l];
      const o = R.dpo.map((_, i) => i).sort((a, b) => R.dpo[a] - R.dpo[b]);
      order.push(o);
      o.forEach((i, j) => {
        let c;
        if (view === "dpo" || view === "rl") {
          const v = view === "dpo" ? R.dpo[i] : R.rl[i];
          c = seqColor(Math.min(1, Math.max(0, (Math.log10(v + R.e) - R.lo) / (R.hi - R.lo))), 1);
        } else {
          const [a, b] = view === "d_rl" ? [R.dpo[i], R.rl[i]] : [R.sft[i], R.dpo[i]];
          c = divColor(Math.max(-CAP, Math.min(CAP, Math.log2((b + R.e) / (a + R.e)))), CAP);
        }
        cells[l][j].setAttribute("fill", c);
      });
      bars[l][0].setAttribute("width", (BW * R.med_rl) / barMax);
      bars[l][1].setAttribute("width", (BW * R.med_sd) / barMax);
    }
    key.replaceChildren();
    const ramp = (stops, left, right) => {
      const s = document.createElement("span");
      s.style.cssText = "display:inline-flex;align-items:center;gap:6px;";
      const g = document.createElement("span");
      g.style.cssText = `display:inline-block;width:120px;height:10px;border-radius:2px;background:linear-gradient(90deg,${stops.join(",")});`;
      s.append(document.createTextNode(left), g, document.createTextNode(right));
      key.appendChild(s);
    };
    if (view === "dpo" || view === "rl") ramp(SEQ, "quiet", "busy (log scale, per layer)");
    else ramp(DIV, `−${Math.abs(toPct(-CAP)).toFixed(0)}% or less`, `+${toPct(CAP).toFixed(0)}% or more`);
    const lg = document.createElement("span");
    lg.style.cssText = "display:inline-flex;gap:14px;margin-left:12px;";
    for (const [c, t] of [["var(--accent)", "DPO → 2600"], ["var(--ink)", "SFT → DPO"]]) {
      const s = document.createElement("span"), k = document.createElement("span");
      k.style.cssText = `display:inline-block;width:14px;height:6px;border-radius:2px;background:${c};margin-right:6px;vertical-align:1px;`;
      s.append(k, document.createTextNode(t)); lg.appendChild(s);
    }
    key.appendChild(lg);
  }
  update();

  div("caption", root).innerHTML =
    `<b>Figure 2: Neuron activity in every layer, before and after RL.</b> Each cell is one neuron's mean activation on ${data.n_items} GSM1k problems. ` +
    `Switch between DPO and step 2600 to compare, or show the change per neuron, with SFT → DPO as a reference. Right: median change per neuron in each layer (all 8,192 neurons).`;
})();
