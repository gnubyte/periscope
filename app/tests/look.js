// What a person would notice on a screen, checked in the page itself: `look` is handed to page.evaluate and answers a
// list of plain sentences, empty when all is well:
//   words that are a mistake (NaN, undefined, null, a {PLACEHOLDER}), also in tips and in the grey text of empty boxes
//   a screen wider than the window · text cut off by its box (unless the box ends it with “…” or scrolls)
//   two pieces of text on top of each other
'use strict';

function look({ skip = [] } = {}) {
  const out = [], bad = /\bundefined\b|\bNaN\b|\bnull\b|\bInfinity\b|\[object |\{[A-Z_]{2,}\}/;
  const say = (s) => { if (out.length < 40 && !out.includes(s)) out.push(s); };
  const cut = (s) => s.replace(/\s+/g, ' ').trim().slice(0, 70);
  const vis = (e) => { const s = getComputedStyle(e); return (!e.checkVisibility || e.checkVisibility()) && s.visibility !== 'hidden' && s.display !== 'none' && +s.opacity > 0.05; };
  const main = document.querySelector('#main');
  if (main && main.scrollWidth > main.clientWidth + 1) say(`the screen is ${main.scrollWidth - main.clientWidth} px wider than the window`);
  for (const e of document.querySelectorAll('[title],[placeholder],[aria-label],[data-tip]')) for (const a of ['title', 'placeholder', 'aria-label', 'data-tip']) { const v = e.getAttribute(a); if (v && bad.test(v)) say(`${a}: “${cut(v)}”`); }
  for (const e of document.querySelectorAll('input,textarea')) if (e.type !== 'checkbox' && bad.test(e.value)) say(`in a box: “${cut(e.value)}”`);
  // every piece of text that is on the screen, with the part of it that its boxes let through
  const W = innerWidth, H = innerHeight, bits = [], walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n; (n = walk.nextNode());) {
    const s = n.nodeValue; if (!s.trim()) continue;
    const e = n.parentElement; if (!e || /^(SCRIPT|STYLE|OPTION|TITLE)$/.test(e.tagName) || !vis(e) || skip.some((x) => e.closest(x))) continue;
    if (bad.test(s)) say(`text: “${cut(s)}”`);
    const r = document.createRange(); r.selectNodeContents(n);
    const all = [...r.getClientRects()].filter((b) => b.width > 1 && b.height > 1); if (!all.length) continue;
    // the boxes around it that cut: [left, top, right, bottom], and whether one of them scrolls or says “…”
    let L = 0, T = 0, R = W, B = H, soft = false, gone = false;
    for (let p = e; p && p !== document.documentElement; p = p.parentElement) {
      const c = getComputedStyle(p); if (c.opacity === '0' || c.visibility === 'hidden') gone = true;
      if (c.textOverflow === 'ellipsis' || (c.webkitLineClamp && c.webkitLineClamp !== 'none')) soft = true;
      if (c.position === 'fixed') break;
      const ox = c.overflowX !== 'visible', oy = c.overflowY !== 'visible'; if (!ox && !oy) continue;
      if (p.hasAttribute('data-scrolls')) soft = true;          // it moves with something that scrolls
      const b = p.getBoundingClientRect(), hard = c.overflowX === 'hidden' || c.overflowX === 'clip', hardY = c.overflowY === 'hidden' || c.overflowY === 'clip';
      for (const x of all) {
        if (hard && !soft && (x.left < b.left - 1.5 || x.right > b.right + 1.5) && x.bottom > b.top && x.top < b.bottom) say(`cut off at the side: “${cut(s)}” in ${name(p)}`);
        if (hardY && !soft && p !== document.body && x.bottom > b.bottom + 2.5 && x.top < b.bottom - 2.5) say(`cut off below: “${cut(s)}” in ${name(p)}`);
      }
      if (c.overflowX === 'auto' || c.overflowX === 'scroll' || c.overflowY === 'auto' || c.overflowY === 'scroll') { if (c.overflowX !== 'hidden') soft = soft || p.scrollWidth > p.clientWidth + 1; }
      if (ox) { L = Math.max(L, b.left); R = Math.min(R, b.right); } if (oy) { T = Math.max(T, b.top); B = Math.min(B, b.bottom); }
    }
    if (gone) continue;
    for (const x of all) {
      if (!soft && x.right > W + 1.5 && x.left < W) say(`runs out of the window: “${cut(s)}”`);
      const b = { l: Math.max(x.left, L), t: Math.max(x.top, T), r: Math.min(x.right, R), b: Math.min(x.bottom, B), e, s };
      if (b.r - b.l > 1 && b.b - b.t > 3) bits.push(b);
    }
  }
  bits.sort((a, b) => a.t - b.t);
  const clear = (c) => c === 'transparent' || /rgba\(.*,\s*0(\.[0-8]\d*)?\)$/.test(c);
  for (let i = 0; i < bits.length; i++) for (let k = i + 1; k < bits.length && bits[k].t < bits[i].b - 3; k++) {
    const a = bits[i], b = bits[k]; if (a.e === b.e) continue;
    const l = Math.max(a.l, b.l), r = Math.min(a.r, b.r), t = Math.max(a.t, b.t), d = Math.min(a.b, b.b); if (r - l < 3 || d - t < 4) continue;
    const top = document.elementFromPoint((l + r) / 2, (t + d) / 2); if (!top) continue;
    // hidden behind something that is painted over it: not on top of each other for the eye
    const upTo = (e, other) => { for (let p = e; p && !p.contains(other); p = p.parentElement) if (!clear(getComputedStyle(p).backgroundColor)) return true; return false; };
    const onA = a.e.contains(top) || top.contains(a.e), onB = b.e.contains(top) || top.contains(b.e);
    if (!onA && !onB) continue;
    if (upTo(a.e, b.e) || upTo(b.e, a.e)) { if (getComputedStyle(a.e).position !== 'static' || a.e.closest('[style*="fixed"],.pop,.modal,.coach') || upTo(top, a.e) || upTo(top, b.e)) continue; }
    say(`on top of each other: “${cut(a.s)}” and “${cut(b.s)}”`);
  }
  return out;
  function name(p) { return p.id ? `#${p.id}` : p.className && typeof p.className === 'string' ? `.${p.className.trim().split(/\s+/).join('.')}` : p.tagName.toLowerCase(); }
}
module.exports = { look };
