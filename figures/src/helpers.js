/* Shared helpers, inlined before each figure. */
const NS = "http://www.w3.org/2000/svg";
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const el = (tag, attrs, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); parent && parent.appendChild(e); return e; };
const div = (cls, parent, text) => { const e = document.createElement("div"); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; parent && parent.appendChild(e); return e; };
const pct = (v) => `${Math.round(100 * v + 1e-9)}%`.replace("-", "−");
const tip = (() => { const t = document.createElement("div"); t.className = "tip"; document.body.appendChild(t); return t; })();
function showTip(ev, lines) {
  tip.replaceChildren();
  for (const [t, b] of lines) { const d = document.createElement(b ? "b" : "div"); d.textContent = t; tip.appendChild(d); }
  tip.style.display = "block";
  const x = Math.min(ev.clientX + 14, innerWidth - tip.offsetWidth - 8);
  tip.style.left = x + "px"; tip.style.top = (ev.clientY + 14) + "px";
}
const hideTip = () => (tip.style.display = "none");
function hover(node, lines) { node.addEventListener("pointermove", (e) => showTip(e, typeof lines === "function" ? lines() : lines)); node.addEventListener("pointerleave", hideTip); }
function legend(parent, items) {   // items: [label, color, kind] kind ∈ dot|hollow|bar|band|diamond|hollow-diamond|tint
  const lg = div("legend", parent);
  for (const [label, color, kind = "dot"] of items) {
    const s = document.createElement("span"), k = document.createElement("span");
    const base = kind.replace("-diamond", "").replace("diamond", "dot");
    k.className = "key " + (base === "tint" ? "bar" : base);
    if (base === "hollow") k.style.color = color; else if (base !== "band") k.style.background = color;
    if (kind.includes("diamond")) { k.style.borderRadius = "1px"; k.style.transform = "rotate(45deg) scale(0.85)"; }
    s.append(k, document.createTextNode(label)); lg.appendChild(s);
  }
  return lg;
}
function panelHead(parent, num, title, sub) {
  const t = div("panel-title", parent), n = document.createElement("span");
  n.className = "num"; n.textContent = num; t.append(n, document.createTextNode(title));
  if (sub) div("panel-sub", parent, sub);
}
function mix(a, b, t) { const p = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)); const A = p(a), B = p(b);
  return "#" + A.map((x, i) => Math.round(x + (B[i] - x) * t).toString(16).padStart(2, "0")).join(""); }
function rampAt(stops, t) { t = Math.max(0, Math.min(1, t)); const n = stops.length - 1, i = Math.min(n - 1, Math.floor(t * n)); return mix(stops[i], stops[i + 1], t * n - i); }
const SEQ = ["--seq-0","--seq-1","--seq-2","--seq-3","--seq-4","--seq-5","--seq-6"].map(css);
const DIV = ["--div-n3","--div-n2","--div-n1","--div-0","--div-p1","--div-p2","--div-p3"].map(css);
const seqColor = (v, max) => rampAt(SEQ, v / max);
const divColor = (v, maxAbs) => rampAt(DIV, 0.5 + v / (2 * maxAbs));
function tokenBg(v, maxAbs) { const a = Math.min(1, Math.abs(v) / maxAbs) * 0.6;
  const c = v >= 0 ? [47, 91, 216] : [200, 50, 95]; return `rgba(${c.join(",")},${a.toFixed(3)})`; }
/* bar with a rounded data end and a square base; horizontal bars grow right from x */
function barPathV(x, y, w, h, r) { r = Math.min(r, w / 2, h); return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`; }
function barPathH(x, y, w, h, r) { r = Math.min(r, h / 2, w); return `M${x},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h - r}Q${x + w},${y + h} ${x + w - r},${y + h}H${x}Z`; }
