// Figure 1: example poles, DPO vs step 2600, in Goodfire's neuron-landscape format. Data: window.POST_DATA.fig1.
// Height = firing strength on the pole's DPO scale; half-width = mean damage per firing at that
// height (fourth root, one scale per pole for both halves); lanes = gate-open (inner) / gate-closed (outer), each as wide
// as its share of the damage at that height. Left half DPO (mirrored), right half step 2600. Dot hover = the firing's
// token in its text, with its strength under both models.
(function () {
  const root = document.getElementById("fig1");
  const data = window.POST_DATA.fig1;
  const OPEN = "var(--accent)", CLOSED = "var(--ochre)";
  const tint = (c) => `color-mix(in srgb, ${c} 22%, var(--surface))`;
  const sci = (v) => v.toExponential(1).replace("e-", "e−");
  const featured = data.poles.filter((p) => p.head);
  const randomPool = data.poles.filter((p) => p.random && !p.head);   // featured poles are not redrawn
  const shown = (t) => t.replace(/\n/g, "↵");

  // ------------------------------------------------------------------ rich tooltip (token in its text)
  function showDot(ev, p, model, dot) {
    const [s, kl, open, , ii, pos, other] = dot;
    const item = data.items[ii], src = data.item_src[ii];
    tip.replaceChildren();
    const b = document.createElement("b");
    b.textContent = `${model === "dpo" ? "DPO" : "Step 2600"} firing`;
    tip.appendChild(b);
    const ln = (t) => { const d = document.createElement("div"); d.textContent = t; tip.appendChild(d); };
    const [sD, sR] = model === "dpo" ? [s, other] : [other, s];
    ln(`strength: DPO ${sD.toFixed(2)} · step 2600 ${sR.toFixed(2)}`);
    ln(`damage ${sci(kl)} nats · gate ${open ? "open" : "closed"}`);
    const box = document.createElement("div");
    box.style.cssText = "font-family:var(--font-mono);font-size:11.5px;line-height:1.6;margin-top:5px;white-space:pre-wrap;word-break:break-word;";
    if (item.t.length) {
      const q = pos - item.p0, lo = Math.max(0, q - data.ctx[0]), hi = Math.min(item.t.length, q + data.ctx[1] + 1);
      box.appendChild(document.createTextNode(lo > 0 ? "…" : ""));
      for (let i = lo; i < hi; i++) {
        const sp = document.createElement("span");
        sp.textContent = shown(data.vocab[item.t[i]]);
        if (i === q) { sp.style.background = tokenBg(p.pole === "pos" ? 0.6 : -0.6, 1); sp.style.boxShadow = "inset 0 -2px 0 var(--ink)"; }
        box.appendChild(sp);
      }
      box.appendChild(document.createTextNode(hi < item.t.length ? "…" : ""));
      tip.appendChild(box);
      const so = document.createElement("div");
      so.style.cssText = "color:var(--ink-3);font-size:11px;margin-top:3px;";
      so.textContent = src === "gsm1k" ? "GSM1k" : "no_robots (CC BY-NC 4.0)";
      tip.appendChild(so);
    } else {
      box.style.color = "var(--ink-3)"; box.style.fontFamily = "var(--font-ui)";
      box.textContent = "GSM1k problem (text not shown)";
      tip.appendChild(box);
    }
    tip.style.display = "block";
    const x = Math.min(ev.clientX + 14, innerWidth - tip.offsetWidth - 8);
    const y = Math.min(ev.clientY + 14, innerHeight - tip.offsetHeight - 8);
    tip.style.left = x + "px"; tip.style.top = y + "px";
  }

  // ------------------------------------------------------------------ landscape
  function drawLandscape(parent, p) {
    const land = p.land;
    const W = 200, H = 230, m = { l: 24, r: 4, t: 18, b: 6 };
    const cx = m.l + (W - m.l - m.r) / 2, HW = (W - m.l - m.r) / 2 - 2;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", style: `max-width:${W}px;display:block`, role: "img",
      "aria-label": `Neuron landscape of ${p.uid}, DPO left and step 2600 right` }, parent);
    const top = land.top, sy = (v) => H - m.b - (v / top) * (H - m.t - m.b);
    const dmax = Math.max(...["dpo", "2600"].flatMap((c) => land.ck[c].levels.map((l) => l[1])));
    const hw = (d) => HW * Math.pow(Math.max(d, 0) / dmax, 0.25);
    for (const t of [0, 0.5, 1].filter((t) => t <= top + 1e-9)) {
      el("line", { x1: m.l - 3, x2: W - m.r, y1: sy(t), y2: sy(t), stroke: "var(--grid)", "stroke-width": 1 }, svg);
      el("text", { x: m.l - 5, y: sy(t) + 3.5, "text-anchor": "end", class: "svg-text", style: "font-size:10px" }, svg).textContent = t === 0 ? "0" : t.toFixed(1);
    }
    el("text", { x: cx - HW / 2, y: 11, "text-anchor": "middle", class: "svg-text" }, svg).textContent = "DPO";
    el("text", { x: cx + HW / 2, y: 11, "text-anchor": "middle", class: "svg-text" }, svg).textContent = "Step 2600";
    for (const [c, dir] of [["dpo", -1], ["2600", 1]]) {
      const L = land.ck[c].levels;
      if (L.length < 2) continue;
      const inner = L.map(([y, d, g]) => [cx + dir * hw(d) * g, sy(y)]);
      const outer = L.map(([y, d]) => [cx + dir * hw(d), sy(y)]);
      const axis = L.map(([y]) => [cx, sy(y)]);
      const poly = (a, b) => "M" + a.map((q) => q.join(",")).join("L") + "L" + b.slice().reverse().map((q) => q.join(",")).join("L") + "Z";
      for (const [d, col] of [[poly(axis, inner), OPEN], [poly(inner, outer), CLOSED]]) {
        const path = el("path", { d, fill: tint(col), stroke: "var(--surface)", "stroke-width": 1.5, "stroke-linejoin": "round" }, svg);
        path.addEventListener("pointermove", (ev) => {
          const r = svg.getBoundingClientRect(), yv = ((H - m.b) - (ev.clientY - r.top) * (H / r.height)) / (H - m.t - m.b) * top;
          const l = L.reduce((a, b) => (Math.abs(b[0] - yv) < Math.abs(a[0] - yv) ? b : a));
          showTip(ev, [[c === "dpo" ? "DPO" : "Step 2600", true], [`strength ${l[0].toFixed(2)}`],
            [`mean damage per firing ${sci(l[1])} nats`], [`gate-open share of damage ${pct(l[2])}`]]);
        });
        path.addEventListener("pointerleave", hideTip);
      }
      const interp = (y) => {
        const i = L.findIndex((l) => l[0] >= y);
        if (i <= 0) return L[Math.max(i, 0)].slice(1);
        const a = L[i - 1], b = L[i], t = (y - a[0]) / (b[0] - a[0]);
        return [a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])];
      };
      const yTop = L[L.length - 1][0];
      for (const dot of land.ck[c].dots) {
        const [s, , open, xr] = dot;
        if (s > yTop) continue;
        const [d, g] = interp(s), w = hw(d);
        const a = open ? 0 : w * g, b = open ? w * g : w;
        if (b - a < 1.2) continue;
        const x = cx + dir * (a + 0.6 + xr * (b - a - 1.2)), y = sy(s);
        el("circle", { cx: x, cy: y, r: 1.7, fill: open ? OPEN : CLOSED, "fill-opacity": 0.85 }, svg);
        const hit = el("circle", { cx: x, cy: y, r: 4.5, fill: "transparent" }, svg);   // hit target larger than the mark
        hit.addEventListener("pointermove", (ev) => showDot(ev, p, c, dot));
        hit.addEventListener("pointerleave", hideTip);
      }
    }
    el("line", { x1: cx, x2: cx, y1: m.t - 3, y2: H - m.b, stroke: "var(--axis)", "stroke-width": 1 }, svg);
  }

  // ------------------------------------------------------------------ one panel
  const txt = (parent, t, css) => { const d = div("", parent, t); d.style.cssText = css; return d; };
  function drawPanel(col, p, head) {
    col.replaceChildren();
    txt(col, head, "font-size:13.5px;font-weight:600;color:var(--ink);min-height:2.6em;line-height:1.3;");
    txt(col, `L${p.layer} · N${p.neuron} ${p.pole}`, "font-family:var(--font-mono);font-size:11px;color:var(--ink-2);margin:2px 0 4px;");
    const lb = txt(col, p.label, "font-size:12.5px;color:var(--ink-2);line-height:1.4;min-height:4.2em;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden;cursor:help;");
    hover(lb, [[p.label, true], [p.desc]]);
    const n = p.score.n, k = (v) => Math.round(v * n);
    const sc = txt(col, "", "font-size:11.5px;color:var(--ink-2);margin:6px 0 4px;line-height:1.4;min-height:2.8em;");
    sc.innerHTML = `Label found: <b style="color:var(--ink)">DPO ${k(p.score.dpo)}/${n}</b> · <b style="color:var(--ink)">RL ${k(p.score["2600"])}/${n}</b> · shuffled ${k(p.score.shuffled)}/${n}`;
    drawLandscape(col, p);
    const lg = txt(col, "", "font-size:11.5px;color:var(--ink-2);line-height:1.5;margin-top:6px;");
    const row = (color, name, a, b) => {
      const r = div("", lg);
      const key = document.createElement("span");
      key.style.cssText = `display:inline-block;width:8px;height:8px;border-radius:50%;background:${color};margin-right:6px;`;
      r.append(key, document.createTextNode(`${name} ${pct(a)} → ${pct(b)}`));
    };
    row(OPEN, "gate-open", p.gate_dmg.dpo, p.gate_dmg["2600"]);
    row(CLOSED, "gate-closed", 1 - p.gate_dmg.dpo, 1 - p.gate_dmg["2600"]);
    txt(lg, `profile ρ ${p.rho.toFixed(2)} · total ×${p.ratio.toFixed(2)}`, "margin-top:2px;");
  }

  // ------------------------------------------------------------------ layout: controls on top, then the row
  const controls = div("controls", root);
  const g = div("ctrl-group", controls);
  div("ctrl-label", g, `Panel 5: a random pole (from ${randomPool.length} labelled poles of randomly sampled neurons)`);
  const seg = div("seg", g);
  const rb = document.createElement("button");
  rb.textContent = "Draw another";
  rb.setAttribute("aria-label", "Random pole: draw another");
  seg.appendChild(rb);
  legend(root, [["gate-open firings", OPEN], ["gate-closed firings", CLOSED]]);

  const grid = div("", root);
  grid.style.cssText = "display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:20px;";
  featured.forEach((p) => drawPanel(div("", grid), p, p.head));
  const rcol = div("", grid);
  let last = randomPool[0];
  rb.onclick = () => {
    let p;
    do { p = randomPool[Math.floor(Math.random() * randomPool.length)]; } while (p === last && randomPool.length > 1);
    last = p; drawPanel(rcol, p, "A random pole");
  };
  drawPanel(rcol, randomPool[0], "A random pole");   // first view fixed, so the static figure is reproducible

  const cap = div("caption", root);
  cap.innerHTML =
    `<b>Figure 1: Example neuron poles before and after RL.</b> Neuron landscapes as in Goodfire's post, DPO (left) vs step 2600 (right): ` +
    `height = firing strength (strongest DPO firing = 1), width = mean damage per firing, lanes = gate-open / gate-closed. ` +
    `"Label found" = blind-label detection on the strongest 0.1% of firings. Hover a dot for its token.`;
})();
