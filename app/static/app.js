const $ = s => document.querySelector(s), css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const el = (t, p = {}, ...c) => { const e = Object.assign(document.createElement(t), p); e.append(...c); return e; };
const clock = s => { s = Math.max(0, s); return `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`; };
const span = s => s < 60 ? `${s.toFixed(s < 10 ? 1 : 0)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
// step on the page: the server stages it covers
const STEPS = [['Read video', ['prepare', 'frames', 'features']], ['Find shots', ['shots']], ['Score frames', ['visual']], ['Describe shots', ['captions']], ['Rate shots', ['saliency']], ['Combine', ['score']]];
// lane: [key, group, name, explanation, colour]
const LANES = [
  ['v_ld', 'visual', 'Local dissimilarity', 'Unlike its closest look-alikes', '--ld'],
  ['v_ld_tr', 'visual', 'Local dissimilarity', 'Unlike its closest look-alikes', '--ld'],
  ['v_gc', 'visual', 'Global consistency', 'Close to the video as a whole', '--gc'],
  ['v_unq', 'visual', 'Uniqueness', 'Not a scene common to many videos', '--unq'],
  ['t_ld', 'text', 'Local dissimilarity', 'Description unlike its closest ones', '--ld'],
  ['t_gc', 'text', 'Global consistency', 'Description fits the whole video', '--gc'],
  ['t_unq', 'text', 'Uniqueness', 'Not a generic description', '--unq'],
  ['saliency', 'llm', 'Saliency', 'Importance rated by a language model', '--sal']];
// tracks each method uses, as RECIPES in pipeline.py (its small shot-level terms count in the score but are not drawn)
const USES = {overview: ['v_ld', 'v_gc', 'v_unq', 't_ld', 't_gc', 't_unq', 'saliency'], highlights: ['v_ld', 't_ld', 't_gc', 'saliency'], ctvsum: ['v_ld_tr', 'v_gc', 'v_unq']};
const GROUPS = {visual: 'From the frames', text: 'From the shot descriptions', llm: 'From the whole story'};
const ABOUT = {overview: 'High for typical moments', highlights: 'High for rare moments', ctvsum: 'The three tracks multiplied'};
let job, D = {}, seen = {}, series = {}, mode = 'overview', pct = 15, sel = null, rendered = null, view = 'summary', want = 0, hoverT = null;

/* ---------- setup ---------- */
let cfg = {};
fetch('/api/config').then(r => r.json()).then(c => {
  cfg = c;
  const g = {free: el('optgroup', {label: 'Free (daily limit)'}), paid: el('optgroup', {label: 'Paid, Qwen-VL'})};
  c.models.forEach(m => (m.free === false ? g.paid : g.free).append(el('option', {value: m.id, textContent: m.id + (m.free === false ? `  $${m.in.toFixed(2)} in / $${m.out.toFixed(2)} out per 1M tokens` : '')})));
  Object.values(g).forEach(x => x.children.length && $('#model').append(x));
  $('#model').value = c.default;
  $('#keyRow').hidden = c.has_key;
}).catch(() => fail('#formError', 'The local server is not answering. Start it with: .venv/bin/python -m app.server'));
const fail = (q, t) => { $(q).textContent = t; $(q).hidden = !t; };
const setFile = () => {
  const f = $('#file').files[0]; if (!f) return;
  $('#dropText').textContent = `${f.name}, ${(f.size / 1e6).toFixed(1)} MB`;
  const v = $('#peek'); if (v.src) URL.revokeObjectURL(v.src);
  v.src = URL.createObjectURL(f) + '#t=1'; v.hidden = false; v.onerror = () => v.hidden = true; v.onloadedmetadata = () => v.hidden = !v.videoWidth;
};
$('#file').onchange = setFile;
let source = 'file';
fetch('/api/samples').then(r => r.json()).then(s => {
  if (!s.length) return;
  const g = {tvsum: el('optgroup', {label: 'TVSum'}), summe: el('optgroup', {label: 'SumMe'})};
  s.forEach(v => g[v.id.split('/')[0]].append(el('option', {value: v.id, textContent: v.title})));
  $('#sample').append(g.tvsum, g.summe); $('#source').hidden = false;
}).catch(() => {});
document.querySelectorAll('#source button').forEach(b => b.onclick = () => {
  source = b.dataset.s; const own = source === 'file'; fail('#formError', '');
  document.querySelectorAll('#source button').forEach(x => x.setAttribute('aria-pressed', x === b));
  $('#drop').hidden = !own; $('#sampleBox').hidden = own; document.querySelectorAll('.own').forEach(x => x.hidden = !own);
});
['dragover', 'dragleave', 'drop'].forEach(t => $('#drop').addEventListener(t, e => {
  e.preventDefault(); $('#drop').classList.toggle('over', t === 'dragover');
  if (t === 'drop' && e.dataTransfer.files.length) { $('#file').files = e.dataTransfer.files; setFile(); }
}));
$('#pct').oninput = e => $('#pctOut').textContent = e.target.value + '%';
const showVlm = () => { $('#vlm').hidden = !$('#useVlm').checked; $('#vlmOff').hidden = $('input[name=mode]:checked').value !== 'ctvsum'; };
$('#useVlm').onchange = showVlm;
// the original method needs no descriptions: do not spend API requests on them unless asked to
let wasOld = false;
$('#setupMode').onchange = e => { const old = e.target.value === 'ctvsum'; if (old !== wasOld) $('#useVlm').checked = !old; wasOld = old; showVlm(); };
$('#again').onclick = () => location.reload();
$('#form').onsubmit = async e => {
  e.preventDefault(); fail('#formError', '');
  const f = $('#file').files[0], vlm = $('#useVlm').checked;
  if (source === 'file' && !f) return fail('#formError', 'Choose a video first.');
  if (source === 'file' && vlm && !cfg.has_key && !$('#key').value.trim()) { $('#key').focus(); return fail('#formError', 'Paste an OpenRouter API key, or turn off shot descriptions to use the frames only.'); }
  const b = new FormData();
  Object.entries({file: f, title: $('#title').value, api_key: $('#key').value, model: $('#model').value, use_vlm: vlm}).forEach(([k, v]) => b.append(k, v));
  $('#go').disabled = true; $('#go').textContent = 'Uploading';
  try {
    const r = source === 'file' ? await fetch('/api/jobs', {method: 'POST', body: b})
      : await fetch('/api/samples', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({id: $('#sample').value})}), j = await r.json();
    if (!r.ok) throw Error(typeof j.detail === 'string' ? j.detail : 'The upload was rejected.');
    job = j.id; mode = $('input[name=mode]:checked').value; pct = +$('#pct').value;
    $('#key').value = ''; $('#setup').hidden = true; $('#bench').hidden = false; $('#again').hidden = false;
    $('#runTitle').textContent = source === 'file' ? $('#title').value || f.name : $('#sample').selectedOptions[0].textContent;
    scrollTo(0, 0); poll();
  } catch (x) { fail('#formError', x.message); $('#go').disabled = false; $('#go').textContent = 'Analyse video'; }
};

/* ---------- progress ---------- */
async function poll() {
  try {
    const r = await fetch(`/api/jobs/${job}`), s = await r.json();
    if (!r.ok) return fail('#runError', s.detail);
    $('#stages').replaceChildren(...STEPS.map(([name, keys]) => {
      const v = keys.map(k => s.stages[k]), all = x => v.every(y => y.state === x), bad = v.find(y => y.state === 'fail');
      const state = bad ? 'fail' : all('done') ? 'done' : all('skip') ? 'skip' : all('wait') ? 'wait' : 'run';
      const li = el('li', {className: state}, name); li.style.setProperty('--p', v.reduce((a, y) => a + (y.state === 'done' ? 1 : y.progress), 0) / v.length);
      const note = bad ? bad.note : keys.length === 1 ? v[0].note : '';
      li.append(el('small', {textContent: note || (state === 'skip' ? 'skipped' : '')})); return li;
    }));
    for (const k of ['meta', 'shots', 'visual', 'captions', 'text', 'saliency', 'scores', 'human'])
      if (s.rev[k] && s.rev[k] !== seen[k]) { D[k] = await (await fetch(`/api/jobs/${job}/part/${k}`)).json(); seen[k] = s.rev[k]; arrive(k); }
    if (D.captions && !s.rev.captions) { delete D.captions; table(); }
    if (s.error) return fail('#runError', s.error);
    if (s.done) return finish();
  } catch (x) { fail('#runError', 'Lost contact with the local server, retrying.'); setTimeout(poll, 2000); return; }
  fail('#runError', ''); setTimeout(poll, 500);
}
function arrive(k) {
  if (k === 'meta') { play(`/runs/${job}/video.mp4`); film(); }
  if (['visual', 'text', 'saliency'].includes(k)) lanes(D[k]);
  if (k === 'shots' || k === 'captions') table();
}

/* ---------- lanes ---------- */
const lanesBox = $('#lanes');
function lane(name, sub, cls) {
  const plot = el('div', {className: 'plot ' + (cls || '')});
  const row = el('div', {className: 'lane'}, el('div', {className: 'name'}, el('span', {textContent: name}), el('small', {textContent: sub})), plot);
  plot.onpointermove = e => { const b = plot.getBoundingClientRect(); inspect(Math.min(1, Math.max(0, (e.clientX - b.left) / b.width)) * D.meta.duration); };
  plot.onclick = () => seek(hoverT);
  plot.classList.add('enter');
  return row;
}
lanesBox.onpointerleave = () => { hoverT = null; };
function film() {
  const axis = el('div', {id: 'axis'}), dur = D.meta.duration, n = lanesBox.clientWidth < 600 ? 3 : 6;
  for (let i = 0; i <= n; i++) { const s = el('span', {textContent: clock(dur * i / n)}); s.style.left = `${100 * i / n}%`; axis.append(s); }
  const row = lane('Video', '', 'film'), T = D.meta.times.length;
  const c = Math.min(T, Math.max(6, Math.round((lanesBox.clientWidth - 210) / (58 * Math.min(1.8, D.meta.aspect)))));
  for (let i = 0; i < c; i++) row.lastChild.append(el('img', {src: `/runs/${job}/t/${Math.floor((i + .5) * T / c)}.jpg`, alt: ''}));
  lanesBox.append(axis, row, el('div', {id: 'head'}));
  moveHead(0);
}
function lanes(d) {
  for (const [key, g, name, sub, col] of LANES) {
    if (!d[key] || series[key]) continue;
    if (!$('#g_' + g)) lanesBox.append(el('div', {className: 'group', id: 'g_' + g, textContent: GROUPS[g]}));
    const row = lane(name, sub); row.lastChild.append(el('canvas')); lanesBox.append(row);
    series[key] = {row, data: d[key], col: css(col)};
  }
  showUsed();
}
function showUsed() {
  for (const [key] of LANES) if (series[key]) series[key].row.hidden = !USES[mode].includes(key);
  for (const g in GROUPS) { const h = $('#g_' + g); if (h) h.hidden = !LANES.some(l => l[1] === g && series[l[0]] && USES[mode].includes(l[0])); }
  redraw();
}
const X = (t, w) => t / D.meta.duration * w;
function draw(s) {
  const c = s.row.querySelector('canvas'), r = devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight; if (!w) return;
  c.width = w * r; c.height = h * r; const g = c.getContext('2d'); g.scale(r, r);
  if (sel) { g.fillStyle = css('--keep') + '2e'; sel.cuts.forEach(([a, b]) => g.fillRect(X(a, w), 0, X(b - a, w), h)); }
  g.strokeStyle = css('--line'); g.beginPath(); g.moveTo(0, h - 3.5); g.lineTo(w, h - 3.5); g.stroke();
  const y = v => h - 4 - v * (h - 9), t = D.meta.times, p = new Path2D(); let last = 0;
  s.data.forEach((v, i) => { const x0 = X(t[i], w), x1 = X(t[i + 1] ?? D.meta.duration, w); p[i ? 'lineTo' : 'moveTo'](x0, y(v)); if (i && last === v || s.data[i + 1] === v) p.lineTo(x1, y(v)); last = v; if (i === s.data.length - 1) p.lineTo(w, y(v)); });
  const f = new Path2D(p); f.lineTo(w, h - 4); f.lineTo(0, h - 4);
  g.fillStyle = s.col + '2b'; g.fill(f); g.strokeStyle = s.col; g.lineWidth = s.wide ? 2 : 1.6; g.lineJoin = 'round'; g.stroke(p);
}
function drawCuts() { strip('#cuts', sel, '--keep'); strip('#humanCuts', sel && sel.human, '--human'); }
function strip(q, sel, col) {
  const box = $(q); if (!box) return; const c = box.querySelector('canvas'), r = devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight;
  c.width = w * r; c.height = h * r; const g = c.getContext('2d'); g.scale(r, r);
  D.shots.forEach((s, i) => { g.fillStyle = sel && sel.whole_shots && sel.shots.includes(i) ? css(col) : css('--line'); g.fillRect(X(s.a, w), 3, Math.max(1, X(s.b - s.a, w) - 1.5), h - 6); });
  if (sel && !sel.whole_shots) { g.fillStyle = css(col); sel.cuts.forEach(([a, b]) => g.fillRect(X(a, w), 3, X(b - a, w), h - 6)); }
}
const redraw = () => { Object.values(series).forEach(draw); drawCuts(); moveHead(); };
new ResizeObserver(redraw).observe(lanesBox);

/* ---------- playhead and inspector ---------- */
let headT = 0;
function moveHead(t = headT) {
  headT = t; const h = $('#head'), p = lanesBox.querySelector('.plot'); if (!h || !p) return;
  h.style.left = p.offsetLeft + X(t, p.clientWidth) + 'px';
}
const player = $('#player');
const play = (url, t = 0) => { if (!player.src.endsWith(url)) { player.src = url; if (t) player.onloadedmetadata = () => { player.currentTime = t; player.onloadedmetadata = null; }; } else player.currentTime = t; };
// time in the original video of the frame on screen (the summary jumps from cut to cut)
function origTime() {
  if (view === 'original' || !rendered) return player.currentTime;
  let t = player.currentTime; for (const [a, b] of rendered.cuts) { if (t < b - a) return a + t; t -= b - a; }
  return rendered.cuts.at(-1)[1];
}
(function tick() { if (D.meta && hoverT === null) { const t = origTime(); if (Math.abs(t - headT) > .03) { moveHead(t); inspect(t, true); } } requestAnimationFrame(tick); })();
function seek(t) { if (t === null) return; setView('original', t); hoverT = null; moveHead(t); inspect(t, true); }
function inspect(t, auto) {
  if (!D.meta) return; if (!auto) hoverT = t; moveHead(t);
  const T = D.meta.times; let i = T.findIndex(x => x > t); i = (i < 0 ? T.length : i) - 1; i = Math.max(0, i);
  const k = D.shots ? D.shots.findIndex(s => t < s.b) : -1, cap = D.captions && k >= 0 && D.captions[k];
  const text = el('p', {}, el('strong', {textContent: clock(t)}), k >= 0 ? `  shot ${k + 1}` : '');
  if (cap) text.append(el('br'), cap);
  const src = `/runs/${job}/t/${i}.jpg`, box = $('#inspect');
  let img = box.querySelector('img'); if (!img) { box.replaceChildren(el('div', {className: 'top'}, img = el('img', {alt: ''}), el('div'))); }
  if (!img.src.endsWith(src)) img.src = src;
  box.querySelector('.top div').replaceChildren(text);
  if (D.scores) text.append(el('br'), el('span', {className: 'note', textContent: `Score ${D.scores[mode].score[i].toFixed(2)} of 1`}));
}

/* ---------- shots ---------- */
function table() {
  $('#tableBox').hidden = !(D.shots && D.captions); if ($('#tableBox').hidden) return;
  $('#rows').replaceChildren(...D.shots.map((s, i) => {
    const b = el('button', {textContent: `${clock(s.a)} to ${clock(s.b)}`, onclick: () => seek(s.a + .01)}), td = x => el('td', {}, x);
    return el('tr', {}, td(sel && sel.shots.includes(i) ? el('span', {className: 'kept', textContent: 'kept'}) : ''), td(b), td(D.captions[i] || ''));
  }));
}

/* ---------- agreement with people (benchmark videos) ---------- */
function metrics() {
  $('#metricBox').hidden = !D.human; if (!D.human) return;
  const names = {overview: 'Overview', highlights: 'Highlights', ctvsum: 'Original CTVSUM', random: 'Random scores'};
  $('#metricRows').replaceChildren(...Object.entries(names).map(([k, n]) => { const [f1, tau, rho] = D.human.metrics[k];
    return el('tr', {className: k === mode ? 'on' : ''}, ...[n, tau.toFixed(3), rho.toFixed(3), (100 * f1).toFixed(1) + '%'].map(x => el('td', {textContent: x}))); }));
}

/* ---------- result ---------- */
function finish() {
  if (!$('#cuts')) {
    lanesBox.append(el('div', {className: 'group', textContent: 'Result'}));
    const row = lane('Final score', '', 'tall'); row.lastChild.append(el('canvas')); lanesBox.append(row);
    series.final = {row, data: D.scores[mode].score, col: css('--ink'), wide: true};
    const cut = lane('Kept shots', 'The best shots that fit the length', 'cutrow'); cut.id = 'cuts'; cut.lastChild.append(el('canvas')); lanesBox.append(cut);
    if (D.human) {
      lanesBox.append(el('div', {className: 'group', textContent: 'Ground truth, for comparison'}));
      const h = lane('Human score', `Average of ${D.human.viewers} people`, 'tall'); h.lastChild.append(el('canvas')); lanesBox.append(h);
      series.human = {row: h, data: D.human.score, col: css('--human'), wide: true};
      const hc = lane('Human choice', 'Shots the human score would keep', 'cutrow'); hc.id = 'humanCuts'; hc.lastChild.append(el('canvas')); lanesBox.append(hc);
    }
  }
  $('#controls').hidden = false; $('#pct2').value = pct; update();
}
async function post(path) {
  const r = await fetch(`/api/jobs/${job}/${path}`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({mode, percent: pct})}), j = await r.json();
  if (!r.ok) throw Error(typeof j.detail === 'string' ? j.detail : 'The summary could not be made.'); return j;
}
async function update() {
  const me = ++want, m = D.scores[mode];
  $('#pct2Out').textContent = pct + '%';
  document.querySelectorAll('#mode button').forEach(b => b.setAttribute('aria-pressed', b.dataset.m === mode));
  showUsed();
  series.final.data = m.score; inspect(headT, true); metrics();
  series.final.row.querySelector('small').textContent = ABOUT[mode];
  $('#download').hidden = true;
  try {
    const s = await post('select'); if (me !== want) return; sel = s; redraw(); table();
    const head = [el('b', {textContent: span(s.seconds)}), ` of ${span(D.meta.duration)} (${(100 * s.share).toFixed(0)}%), ${s.whole_shots ? `${s.shots.length} of ${D.shots.length} shots` : 'the best stretch, because every shot is longer than this length'}`];
    $('#result').replaceChildren(...head, '. Cutting the video.');
    const v = await post('render'); if (me !== want) return;
    rendered = {...v, cuts: s.cuts}; $('#result').replaceChildren(...head, '.');
    Object.assign($('#download'), {href: v.url, download: v.filename, hidden: false}); $('#which').hidden = false; setView('summary');
  } catch (x) { if (me === want) $('#result').textContent = x.message; }
}
function setView(v, t = 0) {
  if (v === 'summary' && !rendered) return; view = v;
  document.querySelectorAll('#which button').forEach(b => b.setAttribute('aria-pressed', b.dataset.w === v));
  play(v === 'summary' ? rendered.url : `/runs/${job}/video.mp4`, t);
}
document.querySelectorAll('#which button').forEach(b => b.onclick = () => setView(b.dataset.w));
document.querySelectorAll('#mode button').forEach(b => b.onclick = () => { mode = b.dataset.m; update(); });
$('#pct2').oninput = e => $('#pct2Out').textContent = e.target.value + '%';
$('#pct2').onchange = e => { pct = +e.target.value; update(); };
