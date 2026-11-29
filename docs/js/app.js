import { startHero } from './hero3d.js';
import { LANDMARKS, SHORT } from './ceph-core.js';
import { measure, diagnose, table, NORMS } from './ortho.js';
import { UI, LANDMARKS_AR } from './i18n.js';

const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const reduceMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

// ---------- language ----------
let lang = 'en';
try { lang = localStorage.getItem('lang') || ((navigator.language || '').startsWith('ar') ? 'ar' : 'en'); } catch { /* storage unavailable */ }
const t = k => UI[lang][k] ?? UI.en[k] ?? k;
let hero = null, pending = null, last = null, lastImg = null, lastBlob = null;
let status = { key: '', busy: false, err: false, anyway: false };

function applyLang() {
  document.documentElement.lang = lang; document.documentElement.dir = lang === 'ar' ? 'rtl' : 'ltr';
  document.querySelectorAll('[data-i]').forEach(el => { el.textContent = t(el.dataset.i); });
  document.querySelectorAll('[data-ih]').forEach(el => { el.innerHTML = t(el.dataset.ih); });
  document.querySelectorAll('[data-ph]').forEach(el => { el.placeholder = t(el.dataset.ph); });
  document.title = lang === 'ar' ? 'DentalDiagnosisAI — تحليل سيفالومتري بالذكاء الاصطناعي لأطباء التقويم' : 'DentalDiagnosisAI — AI Cephalometric Analysis for Orthodontists';
  hero?.setSide(lang === 'ar' ? -1 : 1);
  if (lastImg) render(lastImg, false);
  setStatus(status.key, status.busy, status.err, status.anyway);
}
$('#langBtn').addEventListener('click', () => {
  lang = lang === 'ar' ? 'en' : 'ar';
  try { localStorage.setItem('lang', lang); } catch { /* ignore */ }
  applyLang();
});

try { hero = startHero($('#hero3d')); } catch (e) { console.warn('3D disabled', e); }

// ---------- AI worker ----------
const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
worker.onmessage = ({ data }) => {
  if (data.type === 'status') setStatus('st_' + data.data, true);
  else if (data.type === 'result' && pending) { pending.resolve(data.data); pending = null; }
  else if (data.type === 'error' && pending) { pending.reject(new Error(data.data)); pending = null; }
};
setTimeout(() => worker.postMessage({ type: 'warmup' }), 1500);   // fetch models early so the first analysis is quick

function setStatus(key, busy = false, err = false, anyway = false) {
  status = { key, busy, err, anyway };
  const s = $('#status'); s.className = 'status' + (err ? ' err' : '');
  s.innerHTML = (busy ? '<span class="spinner" aria-hidden="true"></span>' : '') + (key ? `<span>${esc(t(key))}</span>` : '') +
    (anyway ? ` <button class="btn ghost" id="anywayBtn" type="button" style="padding:6px 14px;flex:none">${esc(t('anyway'))}</button>` : '');
  if (anyway) $('#anywayBtn').onclick = () => analyse(lastBlob.blob, lastBlob.name, true);
}
function setError(msg) { status = { key: '', busy: false, err: true, anyway: false }; const s = $('#status'); s.className = 'status err'; s.textContent = msg; }

async function toGray(blob) {
  const bmp = await createImageBitmap(blob, { imageOrientation: 'from-image' });
  const c = new OffscreenCanvas(bmp.width, bmp.height), ctx = c.getContext('2d');
  ctx.drawImage(bmp, 0, 0);
  const d = ctx.getImageData(0, 0, bmp.width, bmp.height).data, g = new Uint8Array(bmp.width * bmp.height);
  for (let i = 0, j = 0; j < g.length; i += 4, j++) g[j] = Math.round(0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]);
  return { bmp, gray: g, width: bmp.width, height: bmp.height };
}

async function analyse(blob, name, force = false) {
  if (pending) return;
  lastBlob = { blob, name }; lastImg = null; $('#results').hidden = true;
  setStatus('st_reading', true); hero?.setScanning(true);
  try {
    const img = await toGray(blob);
    if (img.width < 300 || img.height < 300) { setStatus('errSmall', false, true); return; }
    const r = await new Promise((resolve, reject) => {
      pending = { resolve, reject };
      const buf = img.gray.buffer;
      worker.postMessage({ type: 'analyse', gray: buf, width: img.width, height: img.height }, [buf]);
    });
    // Below 0.3 the image is almost certainly not a lateral ceph; the doctor can still override.
    if (r.score < 0.3 && !force) { setStatus('notCeph', false, true, true); return; }
    lastImg = { img, r, name };
    render(lastImg, true);
    setStatus('');
  } catch (e) {
    setError(e.message || String(e));
  } finally { hero?.setScanning(false); }
}

function render({ img, r, name }, scroll) {
  const mm = parseFloat($('#mm').value) || 0.1, growth = $('#growth').value, pid = $('#pid').value.trim();
  const P = r.points, m = measure(P, mm), dx = diagnose(m, growth, lang), rows = table(m, lang);
  const names = lang === 'ar' ? LANDMARKS_AR : LANDMARKS, sep = lang === 'ar' ? '، ' : ', ';
  const low = r.coarseConfidence.map((c, k) => [c, k]).filter(([c]) => c < 0.5).map(([, k]) => k);
  last = { patientId: pid || null, file: name, mmPerPixel: mm, growth, generated: new Date().toISOString(),
    readAs: { mirrored: r.flipped, inverted: r.inverted, confidence: +r.score.toFixed(3) },
    landmarks: Object.fromEntries(P.map((p, k) => [LANDMARKS[k], { x: +p[0].toFixed(1), y: +p[1].toFixed(1), confidence: +r.coarseConfidence[k].toFixed(3) }])),
    measurements: Object.fromEntries(Object.entries(m).map(([k, v]) => [k, +v.toFixed(2)])),
    diagnosis: diagnose(m, growth, 'en'), diagnosis_ar: diagnose(m, growth, 'ar') };

  $('#rPid').textContent = pid ? `${t('patient')} ${pid}` : t('report');
  $('#rTitle').textContent = `${dx.skeletalClass}${dx.severity ? ` (${dx.severity})` : ''} · ${dx.vertical.split(' (')[0]}`;
  const cc = ['', 'c1', 'c2', 'c3'][dx.classNum], u = lang === 'ar' ? 'ملم' : 'mm';
  $('#badges').innerHTML = [
    `<span class="badge ${cc}">${esc(dx.skeletalClass)} ${esc(t('skeletal'))} · ANB ${m.ANB.toFixed(1)}°</span>`,
    `<span class="badge">${esc(dx.vertical)} · FMA ${m.FMA.toFixed(1)}°</span>`,
    `<span class="badge">${esc(t('overjet'))} ${m.Overjet.toFixed(1)} ${u} · ${esc(t('overbite'))} ${m.Overbite.toFixed(1)} ${u}</span>`,
    dx.duration ? `<span class="badge">${esc(t('est'))} ${esc(dx.duration)}</span>` : ''].join('');
  const flags = [];
  if (r.score < 0.5) flags.push(t('lowQ'));
  if (r.flipped) flags.push(t('flipped'));
  if (r.inverted) flags.push(t('inverted'));
  $('#flags').innerHTML = flags.map(f => `<p class="flag">${esc(f)}</p>`).join('');
  $('#problems').innerHTML = dx.problems.map(p => `<li>${esc(p)}</li>`).join('');
  $('#goals').innerHTML = (dx.goals.length ? dx.goals : [t('defGoal')]).map(p => `<li>${esc(p)}</li>`).join('');
  $('#verify').innerHTML = low.length ? `<div class="verify">⚠ ${esc(t('verify'))} ${low.map(k => esc(names[k])).join(sep)}</div>` : '';
  $('#options').innerHTML = dx.options.map(o => `<article class="opt"><h4>${esc(o.title)}</h4><p>${esc(o.text)}</p><span class="time">⏱ ${esc(o.time)}</span></article>`).join('');
  $('#notes').innerHTML = [...dx.notes, dx.retention, dx.records].map(n => `<div class="note">${esc(n)}</div>`).join('');
  $('#mtable tbody').innerHTML = rows.map(row => {
    const [, , mu, tol] = NORMS[row.key];
    let bar = '';
    if (mu !== null) {
      const lo = mu - 4 * tol, span = 8 * tol, pos = v => Math.max(0, Math.min(100, (v - lo) / span * 100));
      bar = `<div class="range" aria-hidden="true"><i style="left:${pos(mu - tol)}%;right:${100 - pos(mu + tol)}%"></i><b style="left:calc(${pos(row.value)}% - 1px)"></b></div>`;
    }
    const v = row.key === 'FHI' ? row.value.toFixed(2) : row.value.toFixed(1);
    return `<tr><td>${esc(row.label)}</td><td class="v">${v}${row.unit === '°' ? '°' : row.unit ? ' ' + esc(row.unit) : ''}</td><td dir="ltr">${esc(row.norm)}</td><td>${bar}</td><td class="st-${row.flag}">${esc(row.status)}</td></tr>`;
  }).join('');
  $('#results').hidden = false;
  drawXray(img, P, low, scroll);
  if (scroll) $('#results').scrollIntoView({ behavior: reduceMotion() ? 'auto' : 'smooth' });
}

function drawXray(img, P, low, animate) {
  const c = $('#xray'), scale = Math.min(1, 1100 / img.width);
  c.width = Math.round(img.width * scale); c.height = Math.round(img.height * scale);
  const ctx = c.getContext('2d'), s = c.width / 900;
  const pt = n => P[SHORT.indexOf(n)].map(v => v * scale);
  const lines = [['S', 'N', '#38bdf8'], ['N', 'A', '#fbbf24'], ['N', 'B', '#f97316'], ['Po', 'Or', '#34d399'],
    ['Go', 'Me', '#c084fc'], ['Ar', 'Go', '#c084fc'], ['Sn', "Pog'", '#94a3b8'], ['U1', 'L1', '#fb7185']];
  const t0 = performance.now(), dur = (!animate || reduceMotion()) ? 1 : 1400;
  function frame(now) {
    const k = Math.min(1, (now - t0) / dur);
    ctx.drawImage(img.bmp, 0, 0, c.width, c.height);
    ctx.lineCap = 'round';
    lines.forEach(([a, b, col], i) => {
      const f = Math.max(0, Math.min(1, k * lines.length - i * 0.6)); if (!f) return;
      const A = pt(a), Bp = pt(b);
      ctx.strokeStyle = col; ctx.lineWidth = 2.2 * s; ctx.globalAlpha = 0.9;
      ctx.beginPath(); ctx.moveTo(...A); ctx.lineTo(A[0] + (Bp[0] - A[0]) * f, A[1] + (Bp[1] - A[1]) * f); ctx.stroke();
    });
    ctx.globalAlpha = 1; ctx.font = `600 ${Math.round(13 * s)}px Inter, system-ui, sans-serif`;
    P.forEach((p, i) => {
      const f = Math.max(0, Math.min(1, k * 19 - i * 0.7)); if (!f) return;
      const [x, y] = p.map(v => v * scale);
      ctx.fillStyle = low.includes(i) ? '#fbbf24' : '#2dd4bf';
      ctx.beginPath(); ctx.arc(x, y, (4.5 + (1 - f) * 8) * s, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = '#000'; ctx.lineWidth = 3 * s; ctx.strokeText(SHORT[i], x + 8 * s, y - 7 * s);
      ctx.fillStyle = '#fff'; ctx.fillText(SHORT[i], x + 8 * s, y - 7 * s);
    });
    if (k < 1) requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

// ---------- inputs ----------
const drop = $('#drop');
$('#file').addEventListener('change', e => { const f = e.target.files[0]; if (f) analyse(f, f.name); e.target.value = ''; });
['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', e => { const f = e.dataTransfer.files[0]; if (f) analyse(f, f.name); });
document.addEventListener('paste', e => { const f = [...(e.clipboardData?.files || [])][0]; if (f && f.type.startsWith('image/')) analyse(f, f.name || 'pasted-image'); });
$('#sampleBtn').addEventListener('click', async () => {
  $('#analyse').scrollIntoView({ behavior: reduceMotion() ? 'auto' : 'smooth' });
  setStatus('st_sample', true);
  const b = await (await fetch('assets/sample-ceph.jpg')).blob(); analyse(b, 'sample-ceph.jpg');
});
['#growth', '#mm', '#pid'].forEach(id => $(id).addEventListener('change', () => { if (lastImg) render(lastImg, false); }));
$('#printBtn').addEventListener('click', () => print());
$('#jsonBtn').addEventListener('click', () => {
  if (!last) return;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(last, null, 2)], { type: 'application/json' }));
  a.download = `ceph-report${last.patientId ? '-' + last.patientId : ''}.json`; a.click();
});
applyLang();
