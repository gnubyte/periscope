'use strict';
const lines = [];
const $ = (s) => document.querySelector(s);
window.periscope.onSetup((m) => {
  if (m.title) $('#title').textContent = m.title;
  if (m.detail != null) $('#detail').textContent = m.detail;
  if (m.progress != null) $('#bar i').style.width = Math.round(m.progress * 100) + '%';
  if (m.error) { $('#title').textContent = 'Periscope could not start'; $('#detail').textContent = m.error; $('#detail').style.color = '#ffc6d1'; }
  if (m.log) { for (const l of String(m.log).split(/\r?\n/)) if (l.trim()) lines.push(l); while (lines.length > 14) lines.shift(); $('#log').textContent = lines.join('\n'); }
});
