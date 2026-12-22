// Figure 4: reverting parts of the RL update. Data: window.POST_DATA.fig2.
// Layout: controls, four panels with minimal text, then the caption ("Figure 4: ...") below, as in a paper.
// Roles: RL's directions = accent, remainder = ink-3, reverted = ghost (direction part keeps a pale tint).
(function () {
  const root = document.getElementById("fig2");
  const data = window.POST_DATA.fig2;
  const C = Object.fromEntries(data.conditions.map((c) => [c.id, c]));
  const L = data.blocks.length, ZL = data.zoom.layer;
  const pct1 = (x) => `${(100 * x).toFixed(1)}%`;
  const COL = { dk: "var(--accent)", dg: "color-mix(in srgb, var(--accent) 24%, var(--ghost))", rk: "var(--ink-3)", rg: "var(--ghost)" };
  let state = "rl";
  const svgBox = (parent, W, H, label) => el("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", style: `max-width:${W}px`, role: "img", "aria-label": label }, parent);
  function panel(parent, num, title, width) {
    const p = div("col panel", parent);
    if (width) { p.style.flex = `1 1 ${width}px`; p.style.maxWidth = `${width}px`; }
    panelHead(p, num, title);
    return p;
  }

  // ------------------------------------------------------------------ controls
  const controls = div("controls", root);
  const groups = [
    ["Baseline", [["rl", "Nothing reverted"]]],
    ["20% of MLP neurons", [["n_mask20", "Learned set"], ["n_rand20", "Random"]]],
    ["All of RL's directions, every matrix", [["d_all", "RL's"], ["d_rand", "Random"]]],
  ];
  const buttons = {};
  for (const [label, items] of groups) {
    const have = items.filter(([id]) => C[id]);
    if (!have.length) continue;
    const g = div("ctrl-group", controls);
    div("ctrl-label", g, label);
    const seg = div("seg", g);
    for (const [id, name] of have) {
      const b = document.createElement("button");
      b.type = "button"; b.textContent = name; b.setAttribute("aria-pressed", "false");
      b.setAttribute("aria-label", `${label}: ${name}`);
      b.addEventListener("click", () => update(id));
      seg.appendChild(b); buttons[id] = b;
    }
  }

  // ------------------------------------------------------------------ panel 1: weight change by layer
  const row1 = div("row", root);
  const pA = panel(row1, "1", "Weight change by layer", 330);
  const W_A = 330, rowH = 19, top = 22, labW = 30, attnX = labW + 6, attnW = 82, mlpX = attnX + attnW + 16, mlpW = W_A - mlpX - 4;
  const maxE = Math.max(...data.blocks.map((b) => Math.max(b.attn.energy, b.mlp.energy)));
  const scaleE = mlpW / maxE;
  const svgA = svgBox(pA, W_A, top + L * rowH + 4, "Squared norm of the RL weight change per layer and block");
  el("text", { x: attnX, y: 12, class: "svg-text" }, svgA).textContent = "Attention";
  el("text", { x: mlpX, y: 12, class: "svg-text" }, svgA).textContent = "MLP";
  const barRefs = [];
  for (let l = 0; l < L; l++) {
    const y = top + l * rowH;
    el("text", { x: 0, y: y + 11, class: "svg-text" }, svgA).textContent = `L${l}`;
    const refs = {};
    for (const [blk, x0] of [["attn", attnX], ["mlp", mlpX]]) {
      const b = data.blocks[l][blk];
      const w = b.energy * scaleE, ws = w * b.spike_frac;
      const g = el("g", {}, svgA);
      const segs = Object.fromEntries(["dk", "dg", "rk", "rg"].map((k) => [k, el("path", { fill: COL[k], "data-y": y, "data-h": 13 }, g)]));
      const hit = el("rect", { x: x0, y: y - 3, width: w + 4, height: rowH, fill: "transparent" }, g);
      hover(hit, () => {
        const r = C[state].layers[l][blk];
        return [[`Layer ${l}, ${blk === "attn" ? "attention" : "MLP"}`, true],
          [`${pct(b.spike_frac)} of this block's change lies along RL's directions`],
          [`Reverted: ${pct(r[0])} of the direction part, ${pct(r[1])} of the remainder`]];
      });
      refs[blk] = { segs, x0, w, ws };
    }
    barRefs.push(refs);
  }
  legend(pA, [["along RL's directions", COL.dk, "bar"], ["remainder", COL.rk, "bar"], ["reverted", COL.dg, "bar"]]);

  // ------------------------------------------------------------------ panel 2: accuracy
  const pB = panel(row1, "2", "GSM1k accuracy");
  pB.style.flex = "1 1 520px";
  const stats = div("stats", pB);
  const mkStat = (label) => { const s = div("stat", stats); const v = div("v", s); div("l", s, label); const ci = div("ci", s); return [v, ci]; };
  const [sGain, sGainCI] = mkStat("of RL's gain lost"), [sNorm] = mkStat("of the update reverted"), [sAcc] = mkStat("accuracy");
  sGain.classList.add("accent");
  const kinds = data.kinds;
  const groupsDots = [["gained", "DPO ✗ → RL ✓"], ["both", "both ✓"], ["lost", "DPO ✓ → RL ✗"], ["neither", "both ✗"]];
  const W_B = 640, pitch = 11, perRow = Math.floor((W_B - 4) / pitch);
  const counts = {};
  kinds.forEach((k) => (counts[k] = (counts[k] || 0) + 1));
  const exIndex = new Map(data.examples.map((e) => [e.index, e]));
  const svgB = el("svg", { width: "100%", style: `max-width:${W_B}px`, role: "img", "aria-label": "Problems answered correctly under the selected reversion" }, pB);
  const dots = new Array(kinds.length), groupCount = {};
  let yy = 0, idx = 0;
  for (const [k, label] of groupsDots) {
    yy += 16;
    el("text", { x: 0, y: yy, class: k === "gained" ? "svg-text-strong" : "svg-text" }, svgB).textContent = `${label} (${counts[k]})`;
    groupCount[k] = el("text", { x: W_B - 2, y: yy, "text-anchor": "end", class: "svg-text" }, svgB);
    yy += 12;
    for (let j = 0; j < counts[k]; j++, idx++) {
      const cx = 5 + (j % perRow) * pitch, cy = yy + Math.floor(j / perRow) * pitch;
      const ex = exIndex.get(idx);
      dots[idx] = el("circle", { cx, cy, r: 4, class: "anim", "stroke-width": 1.2 }, svgB);
      if (ex) {
        el("circle", { cx, cy, r: 6.5, fill: "none", stroke: "var(--ink-2)", "stroke-width": 1 }, svgB);
        const hit = el("circle", { cx, cy, r: 9, fill: "transparent", style: "cursor:pointer" }, svgB);
        hit.addEventListener("click", () => showCard(ex));
        hover(hit, [["Open this problem", true]]);
      }
    }
    yy += Math.ceil(counts[k] / perRow) * pitch;
  }
  svgB.setAttribute("viewBox", `0 0 ${W_B} ${yy + 4}`);
  const card = div("card", pB);
  card.style.display = "none";
  function showCard(ex) {
    card._ex = ex;
    card.replaceChildren();
    card.style.display = "block";
    div("q", card, ex.question);
    const g = div("ans", card);
    const order = state === "rl" ? ["dpo", "rl"] : ["dpo", "rl", state];
    for (const cid of order) {
      const a = ex.answers[cid];
      div("who", g, cid === "dpo" ? "DPO" : cid === "rl" ? "RL" : `RL, reverted: ${C[cid].label.toLowerCase()}`);
      const body = div("body", g), m = document.createElement("span");
      m.className = a.correct ? "ok" : "bad";
      m.textContent = a.correct ? "✓ " : "✗ ";
      body.append(m, document.createTextNode(a.text));
    }
    div("panel-sub", card, `Reference answer: ${ex.gold}. Problem from GSM1k (Zhang et al., 2024).`).style.marginTop = "6px";
  }

  // ------------------------------------------------------------------ panel 3: per neuron
  const row2 = div("row", root);
  const pC = panel(row2, "3", `Weight change per neuron, layer ${ZL}`, 470);
  const N = data.zoom.neurons.length, W_C = 470, H_C = 120, bw = W_C / N - 2;
  const maxT = Math.max(...data.zoom.neurons.map((n) => n.total));
  const svgC = svgBox(pC, W_C, H_C + 4, "RL weight change per neuron in one layer");
  el("line", { x1: 0, x2: W_C, y1: H_C + 0.5, y2: H_C + 0.5, stroke: "var(--axis)" }, svgC);
  const nb = data.zoom.neurons.map((n, i) => {
    const x = i * (bw + 2), g = el("g", {}, svgC);
    const s = Object.fromEntries(["dk", "dg", "rk", "rg"].map((k) => [k, el("path", { fill: COL[k], "data-x": x, "data-w": bw }, g)]));
    const hit = el("rect", { x: x - 1, y: 0, width: bw + 2, height: H_C, fill: "transparent" }, g);
    hover(hit, [[`Layer ${ZL}, neuron ${n.n}`, true], [`${pct(n.spike / n.total)} of its change lies along RL's directions`],
      [n.mask20 ? "In the learned 20% set" : "Not in the learned 20% set"]]);
    return { n, s };
  });

  // ------------------------------------------------------------------ panel 4: matrix crop
  const pD = panel(row2, "4", `Layer ${ZL} up-projection, 40 × 40 crop`, 450);
  const CR = data.crop, nC = CR.full.length, cs = 5;
  const cropMax = Math.max(...CR.full.flat().map(Math.abs));
  const svgD = svgBox(pD, 2 * nC * cs + 40, nC * cs + 20, "Weight change before and after reverting");
  el("text", { x: 0, y: 11, class: "svg-text" }, svgD).textContent = "RL − DPO";
  el("text", { x: nC * cs + 40, y: 11, class: "svg-text" }, svgD).textContent = "after reverting";
  const cellsAfter = [];
  for (let i = 0; i < nC; i++) for (let j = 0; j < nC; j++) {
    el("rect", { x: j * cs + 0.5, y: 18 + i * cs + 0.5, width: cs - 1, height: cs - 1, rx: 1, fill: divColor(CR.full[i][j], cropMax) }, svgD);
    cellsAfter.push(el("rect", { x: nC * cs + 40 + j * cs + 0.5, y: 18 + i * cs + 0.5, width: cs - 1, height: cs - 1, rx: 1, class: "anim" }, svgD));
  }
  el("text", { x: nC * cs + 14, y: 18 + (nC * cs) / 2 + 4, class: "svg-text-strong" }, svgD).textContent = "→";

  // ------------------------------------------------------------------ caption (below the figure)
  const D_ = data.dirs;
  const cap = div("caption", root);
  cap.innerHTML =
    `<b>Figure 4: Reverting parts of the RL update.</b> Each button sets part of the RL model back to its DPO weights. Neuron "Random" reverts a random 20% of neurons; direction "Random" instead subtracts a change of the same size and spectrum in random directions, leaving RL's update in place. ` +
    `RL's directions: the singular directions of each matrix's weight change above a bf16-noise null (about ${Math.round(D_.mlp.median / 10) * 10} per MLP matrix, ${Math.round(D_.self_attn.median / 10) * 10} per attention matrix). ` +
    `(1) weight change per layer; (2) GSM1k problems, filled = correct; (3) per-neuron change, layer ${ZL}; (4) a crop of one weight matrix.`;

  // ------------------------------------------------------------------ update
  // Stacked bar as paths: 1.5px gaps between non-empty segments, rounded data end on the last.
  function setBar(segs, x0, wDir, wRest, fDir, fRest, horizontal, base) {
    const parts = [["dk", wDir * (1 - fDir)], ["dg", wDir * fDir], ["rk", wRest * (1 - fRest)], ["rg", wRest * fRest]];
    const GAP = horizontal ? 1.5 : 1;
    const shown = parts.filter(([, w]) => w > GAP + 0.5);
    let pos = 0;
    for (const [k] of parts) segs[k].setAttribute("d", "");
    shown.forEach(([k, w], i) => {
      const r = segs[k], last = i === shown.length - 1, len = w - (last ? 0 : GAP);
      if (horizontal) {
        const y = +r.getAttribute("data-y"), h = +r.getAttribute("data-h");
        r.setAttribute("d", last ? barPathH(x0 + pos, y, len, h, 3) : `M${x0 + pos},${y}h${len}v${h}h${-len}Z`);
      } else {
        const x = +r.getAttribute("data-x"), w2 = +r.getAttribute("data-w");
        r.setAttribute("d", last ? barPathV(x, base - pos - len, w2, len, 1) : `M${x},${base - pos - len}h${w2}v${len}h${-w2}Z`);
      }
      pos += w;
    });
  }

  function update(id) {
    state = id;
    const c = C[id];
    for (const [k, b] of Object.entries(buttons)) b.setAttribute("aria-pressed", String(k === id));
    for (let l = 0; l < L; l++) for (const blk of ["attn", "mlp"]) {
      const r = barRefs[l][blk], [fd, fr] = c.layers[l][blk];
      setBar(r.segs, r.x0, r.ws, r.w - r.ws, fd, fr, true);
    }
    sGain.textContent = id === "rl" ? "0%" : pct(c.share_lost);
    sGainCI.textContent = c.ci ? `95% interval ${pct(c.ci[0])} to ${pct(c.ci[1])}` : "";
    sNorm.textContent = pct(c.frac_change_removed);
    sAcc.textContent = pct1(c.acc);
    let still = 0;
    for (let i = 0; i < dots.length; i++) {
      const ok = c.correct[i] === "1";
      dots[i].setAttribute("fill", ok ? "var(--ink)" : "var(--surface)");
      dots[i].setAttribute("stroke", ok ? "var(--ink)" : "var(--axis)");
      if (ok && kinds[i] === "gained") still++;
    }
    groupCount.gained.textContent = `${still} of ${counts.gained} correct`;
    const zl = c.layers[ZL].mlp;
    for (const { n, s } of nb) {
      const hT = (n.total / maxT) * (H_C - 4), hD = hT * (n.spike / n.total);
      let fd = zl[0], fr = zl[1];
      if (id === "n_mask20" || id === "n_rand20") { const on = id === "n_mask20" ? n.mask20 : n.rand20; fd = fr = on ? 1 : 0; }
      setBar(s, 0, hD, hT - hD, fd, fr, false, H_C);
    }
    for (let i = 0; i < nC; i++) {
      const rowGone = (id === "n_mask20" && CR.mask20[i]) || (id === "n_rand20" && CR.rand20[i]);
      for (let j = 0; j < nC; j++) {
        let v = CR.full[i][j];
        if (rowGone) v = 0;
        else if (id === "d_all") v = CR.rest[i][j];
        cellsAfter[i * nC + j].setAttribute("fill", divColor(v, cropMax));
      }
    }
    if (card._ex) showCard(card._ex);
  }
  update("rl");
})();
