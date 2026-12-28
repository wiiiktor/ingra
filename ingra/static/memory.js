// The memory page: a conversation the model never sees, the graph code built from it, and what the model reads
// from that graph for a question; next to it, the answer of the same model with the whole conversation in context.
// Replays use the same local files in the browser demo and in the installed application.
const { ForceGraph3D, THREE } = window.IngraViz;
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const short = (s, n) => { s = String(s ?? '').replace(/\s+/g, ' ').trim(); return s.length > n ? s.slice(0, n - 1) + '…' : s; };
const kTok = (n) => (n >= 10000 ? Math.round(n / 1000) + 'k' : n >= 1000 ? (n / 1000).toFixed(1) + 'k' : String(n || 0));
const INK = '#16170f', SEED = '#e0a800', PICK = '#1f8f3e', GOLD = '#ff5a4e';
const WHO = { user: '#59d478', assistant: '#ffd43b' };
const OTHER = ['#59d478', '#ffd43b', '#d9c8ff', '#9ad7ff', '#ffb3a6'];
const BASE = 0.3;                                   // older parts are 70% transparent unless hovered or read
const S = { rep: null, nodes: [], links: [], byId: new Map(), timers: [], arm: 'graph', q: 0, hover: null, state: 'idle' };
const V = {};

function later(fn, ms) { S.timers.push(setTimeout(fn, ms)); }
function stop() { S.timers.forEach(clearTimeout); S.timers = []; }

// ---------------------------------------------------------------- graph view
function initViz() {
  const el = $('viz');
  V.g = ForceGraph3D({ controlType: 'orbit' })(el)
    .backgroundColor('rgba(0,0,0,0)').showNavInfo(false).numDimensions(2)
    .width(el.clientWidth).height(el.clientHeight)
    .nodeThreeObject(makeNode).nodeThreeObjectExtend(false).nodeLabel(() => '')
    .linkColor((l) => (l.kind === 'next' ? INK : '#8a8d80')).linkOpacity(0.22).linkWidth(0)
    .onNodeHover(hover).onNodeClick((n) => focus(n, true)).onBackgroundClick(() => { $('tip').style.display = 'none'; })
    .cooldownTime(12000).d3VelocityDecay(0.28);
  V.g.d3Force('link').distance((l) => (l.kind === 'next' ? 7 : 34)).strength((l) => (l.kind === 'next' ? 0.9 : 0.04));
  V.g.d3Force('charge').strength(-16).distanceMax(260);
  const gravity = (alpha) => { for (const n of gravity.nodes || []) { n.vx -= (n.x || 0) * 0.02 * alpha; n.vy -= (n.y || 0) * 0.02 * alpha; } };
  gravity.initialize = (nodes) => { gravity.nodes = nodes; };
  V.g.d3Force('gravity', gravity);
  const c = V.g.controls();
  c.enableRotate = false; c.enableDamping = true; c.screenSpacePanning = true;
  V.g.cameraPosition({ x: 0, y: 0, z: 900 });
  new ResizeObserver(() => V.g.width(el.clientWidth).height(el.clientHeight)).observe(el);
}

function makeNode(n) {
  const grp = new THREE.Group();
  const ring = new THREE.Mesh(new THREE.RingGeometry(n.r * 1.25, n.r * 1.9, 28),
    new THREE.MeshBasicMaterial({ color: INK, transparent: true, opacity: 0, depthWrite: false }));
  const disc = new THREE.Mesh(new THREE.CircleGeometry(n.r, 20),
    new THREE.MeshBasicMaterial({ color: n.color, transparent: true, opacity: n.op ?? BASE, depthWrite: false }));
  grp.add(ring); grp.add(disc);
  n.__disc = disc; n.__ring = ring;
  return grp;
}

function look(n) {
  // what a part looks like now: its state on top of its speaker's colour
  if (!n.__disc) return;
  let op = n.op ?? BASE, ring = 0, rc = INK, col = n.color;
  if (S.state === 'heat' || S.state === 'read') {
    const h = n.heat || 0;
    op = 0.12 + 0.88 * Math.min(1, Math.sqrt(h));
    if (h > 0.02) col = mix(n.color, PICK, Math.min(1, h * 1.5));
  }
  if (n.seed && S.state !== 'idle') { ring = 1; rc = SEED; op = Math.max(op, 0.95); }
  if (S.state === 'read') {
    op = n.pick ? 1 : 0.22;
    if (!n.pick) ring = 0.2;
    if (n.pick) { ring = 1; rc = PICK; col = n.color; }
    if (n.gold) { ring = 1; rc = GOLD; op = Math.max(op, 0.9); }
  }
  if (S.hover === n) op = 1;
  n.__disc.material.opacity = op;
  n.__disc.material.color.set(col);
  n.__ring.material.opacity = ring;
  n.__ring.material.color.set(rc);
}
const relookAll = () => S.nodes.forEach(look);

function mix(a, b, t) {
  const ca = new THREE.Color(a), cb = new THREE.Color(b);
  return '#' + ca.lerp(cb, t).getHexString();
}

function hover(n) {
  const prev = S.hover;
  S.hover = n || null;
  if (prev) look(prev);
  if (n) { look(n); tip(n); } else if (!S.pinned) $('tip').style.display = 'none';
}

function tip(n) {
  const p = n.part;
  $('tip').innerHTML = `<b>${esc(p.head || '')}</b>\n<span class="who">${esc(p.who || '')}</span>${p.n > 1 ? ` (part ${p.k} of ${p.n})` : ''}: ` +
    esc(short(p.text, 700));
  $('tip').style.display = 'block';
}

function focus(n, pin) {
  if (!n) return;
  V.g.cameraPosition({ x: n.x, y: n.y, z: 260 }, { x: n.x, y: n.y, z: 0 }, 900);
  if (pin) tip(n);
}

// ---------------------------------------------------------------- replays
async function boot() {
  initViz();
  let index = [];
  try { index = await fetch('memory/index.json', { cache: 'no-cache' }).then((r) => r.json()); } catch (e) { /* none yet */ }
  const sel = $('pick');
  sel.innerHTML = index.map((e) => `<option value="${esc(e.file)}">${esc(short(e.title, 70))}</option>`).join('');
  sel.onchange = () => load(sel.value);
  $('btnPlay').onclick = () => replay();
  $('btnAsk').onclick = () => ask();
  const want = new URLSearchParams(location.search).get('r');
  const live = await liveMode();
  if (want && index.some((r) => r.file === want)) sel.value = want;
  if (live && (!want || sel.value === '@live')) await loadLive();
  else if (index.length) { await load(sel.value || index[0].file); if (!matchMedia("(prefers-reduced-motion: reduce)").matches) replay(); else ask(); }
  else $('qText').textContent = 'No recorded examples found.';
}

// ---------------------------------------------------------------- live (served by ingra.web on this computer)
async function liveMode() {
  if (!["127.0.0.1", "localhost", "::1", "[::1]"].includes(location.hostname)) return false;
  let info = null;
  try { info = await fetch('/api/info').then((r) => (r.ok ? r.json() : null)); } catch (e) { info = null; }
  if (!info || !info.live) return false;
  $('liveCard').classList.remove('hidden');
  const sel = $('pick');
  sel.insertAdjacentHTML('afterbegin', '<option value="@live">Your conversation (live)</option>');
  sel.value = '@live';
  $('liveSend').onclick = send;
  $('liveIn').onkeydown = (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); } };
  return true;
}

async function loadLive() {
  const response = await fetch('/api/conversation?name=you', { cache: 'no-cache' });
  if (!response.ok) {
    $('liveMeta').textContent = 'Could not load memory. Check E5-small and your server logs.';
    return;
  }
  const c = await response.json();
  const tokens = c.parts.reduce((a, p) => a + p.text.length, 0) / 3.3;
  render({ id: 'you', bench: 'live', source: 'your conversation, on this computer', task: '', tokens, turns: c.turns,
    sessions: c.sessions, parts: c.parts, similar: c.similar, hubs: c.hubs, evidence: [], questions: [] });
  $('liveLog').replaceChildren();
  for (const p of c.parts) say(p.who === 'user' ? 'user' : 'bot', p.text);
  $('qCard').classList.add('hidden'); $('ansCard').classList.add('hidden');
}

function say(who, text, note) {
  $('liveLog').insertAdjacentHTML('beforeend', `<div class="lm ${who}">${esc(text)}${note ? `<small>${esc(note)}</small>` : ''}</div>`);
  $('liveLog').scrollTop = 1e9;
}

async function send() {
  const text = $('liveIn').value.trim();
  if (!text || S.sending) return;
  if (S.rep?.bench !== 'live') { $('pick').value = '@live'; await loadLive(); }
  S.sending = true; $('liveSend').disabled = true; $('liveIn').value = '';
  say('user', text);
  $('liveMeta').textContent = 'reading its graph…';
  let r;
  try {
    r = await fetch('/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text, conversation: 'you' }) }).then((x) => x.json());
  } catch (e) { r = {}; }
  S.sending = false; $('liveSend').disabled = false;
  if (!Array.isArray(r.parts) || typeof r.reply !== "string") {
    say("bot", "Could not reach the reader. Check the server address and model name.");
    $("liveMeta").textContent = "No response";
    return;
  }
  const read = new Set(r.read || []);
  for (const n of S.nodes) { n.seed = false; n.pick = read.has(n.id); n.heat = n.pick ? 1 : 0; }
  S.state = 'read'; relookAll();
  const sent = (r.prompt_tokens || []).reduce((a, b) => a + b, 0);
  say('bot', r.reply, `read ${read.size} parts, ${kTok(sent)} tokens` + (r.levels > 1 ? ` · rung ${r.level} of ${r.levels}` : '') +
    (r.full ? ' · the whole conversation' : ''));
  $('liveMeta').textContent = `${r.sec ?? '?'} s · prompt tokens estimated from character count`;
  $('stRead').textContent = `${kTok(sent)} tokens`;
  // the turn goes into the graph: new parts, linked to the one before them and to their nearest parts
  for (const p of r.parts || []) {
    S.rep.parts.push(p);
    const n = nodeOf(p, S.color(p.who), S.gold); n.op = 1;
    S.nodes.push(n); S.byId.set(n.id, n);
    const prev = S.rep.parts[S.rep.parts.length - 2];
    if (prev && prev.session === p.session && prev.i !== p.i) S.links.push({ source: prev.i, target: p.i, kind: 'next' });
    for (const [j] of (r.similar || {})[p.i] || []) S.links.push({ source: p.i, target: j, kind: 'similar' });
    later(() => { n.op = BASE; look(n); }, 2500);
  }
  S.rep.turns = r.turns ?? S.rep.turns;
  $('stConv').textContent = `${S.rep.turns} turns`;
  $('stCtx').textContent = `${kTok(S.rep.parts.reduce((a, p) => a + p.text.length, 0) / 3.3)} tokens`;
  V.g.graphData({ nodes: S.nodes, links: S.links });
}

async function load(file) {
  if (file === '@live') return loadLive();
  render(await fetch('memory/' + file, { cache: 'no-cache' }).then((r) => r.json()));
}

function nodeOf(p, color, gold) {
  return { id: p.i, part: p, color, r: 1.6 + Math.min(4.5, Math.sqrt(p.text.length) / 9), gold: gold.has(p.turn), op: BASE };
}

function render(rep) {
  stop();
  S.rep = rep; S.q = 0; S.state = 'idle';
  const speakers = [...new Set(rep.parts.map((p) => p.who))];
  const color = (w) => WHO[w] || OTHER[speakers.indexOf(w) % OTHER.length];
  const gold = new Set(rep.evidence || []);
  S.color = color; S.gold = gold;
  S.nodes = rep.parts.map((p) => nodeOf(p, color(p.who), gold));
  S.byId = new Map(S.nodes.map((n) => [n.id, n]));
  S.links = [];
  for (let i = 1; i < rep.parts.length; i++) {
    if (rep.parts[i].session === rep.parts[i - 1].session) S.links.push({ source: i - 1, target: i, kind: 'next' });
  }
  rep.similar.forEach((v, i) => v.forEach(([j]) => { if (i < j) S.links.push({ source: i, target: j, kind: 'similar' }); }));
  const words = Object.values(rep.hubs || {}).reduce((a, v) => a + v.length, 0);
  // the model's own count of the whole conversation when the replay has it, else an estimate from characters
  const real = rep.questions?.[0]?.arms?.context?.tokens || rep.tokens;
  $('pickMeta').innerHTML = `${rep.turns} turns in ${rep.sessions} sessions · ${kTok(real)} tokens · ` +
    `${Object.keys(rep.hubs || {}).length} hub words (${words} links) · from ${esc(rep.source)}`;
  $('stConv').textContent = `${rep.turns} turns`;
  $('stCtx').textContent = `${kTok(real)} tokens`;
  $('stRead').textContent = '–';
  $('qCard').classList.toggle('hidden', !rep.questions.length); $('ansCard').classList.toggle('hidden', !rep.questions.length);
  showQuestion();
  V.g.graphData({ nodes: S.nodes, links: S.links });
  later(() => V.g.zoomToFit(700, Math.min(115, $('viz').clientWidth * 0.18)), 2500);
  $('foot').innerHTML = '<a href="https://github.com/wiiiktor/ingra">Ingra on GitHub</a> · ' +
    '<a href="https://github.com/wiiiktor/ingra/blob/main/docs/RESULTS.md">Full benchmark results</a> · ' +
    esc(rep.source);
}

function showQuestion() {
  const q = S.rep.questions[S.q];
  $('qText').textContent = q ? q.q : '–';
  $('qMeta').textContent = q ? [q.type, q.date && `asked on ${q.date}`].filter(Boolean).join(' · ') : '';
  for (const id of ['ansCtx', 'ansGraph', 'ansGold']) { $(id).className = 'ans' + (id === 'ansGold' ? ' gold' : ''); $(id).querySelector('span').textContent = '–'; }
  $('readList').innerHTML = '';
  for (const n of S.nodes) { n.seed = false; n.heat = 0; n.pick = false; }
}

function replay() {
  // the conversation goes into the graph session by session, then the question is asked
  stop();
  S.state = 'idle';
  showQuestion();
  const rep = S.rep;
  const sessions = [...new Set(rep.parts.map((p) => p.session))];
  const step = Math.max(40, Math.min(220, 9000 / sessions.length));
  const shown = new Set();
  V.g.graphData({ nodes: [], links: [] });
  sessions.forEach((s, k) => later(() => {
    for (const n of S.nodes) if (n.part.session === s) { shown.add(n.id); n.op = 1; }
    const nodes = S.nodes.filter((n) => shown.has(n.id));
    const links = S.links.filter((l) => shown.has(idOf(l.source)) && shown.has(idOf(l.target)));
    V.g.graphData({ nodes, links });
    $('stConv').textContent = `${nodes.length ? nodes[nodes.length - 1].part.turn + 1 : 0} turns`;
    $('stCtx').textContent = `${kTok(Math.ceil(nodes.reduce((a, n) => a + n.part.text.length, 0) / 3.3))} tokens`;
    later(() => { for (const n of S.nodes) if (n.part.session === s) { n.op = BASE; look(n); } }, 1600);
    step1(k === sessions.length - 1 ? 2 : 1);
  }, k * step));
  later(() => { V.g.zoomToFit(700, Math.min(115, $('viz').clientWidth * 0.18)); ask(); }, sessions.length * step + 1800);
}

const idOf = (x) => (typeof x === 'object' && x ? x.id : x);

function step1(k) { document.querySelectorAll('.step').forEach((el) => el.classList.toggle('on', +el.dataset.step === k)); }

function ask() {
  stop();
  const q = S.rep.questions[S.q];
  if (!q) return;
  showQuestion();
  const arm = q.arms[S.arm] || q.arms.graph || {};
  const pick = new Set(arm.chosen || []);
  for (const n of S.nodes) { n.seed = q.seeds.includes(n.id); n.heat = +(q.heat[n.id] || 0); n.pick = pick.has(n.id); }
  V.g.graphData({ nodes: S.nodes, links: S.links });
  $('stConv').textContent = S.rep.turns + ' turns';
  $('stCtx').textContent = kTok(q.arms.context.tokens) + ' tokens';
  step1(3);
  S.state = 'seed'; relookAll();
  later(() => { S.state = 'heat'; relookAll(); }, 1100);
  later(() => { S.state = 'read'; relookAll(); answers(q, arm); }, 2600);
}

function answers(q, arm) {
  const ctx = q.arms.context || {};
  const put = (id, a, label) => {
    const el = $(id);
    el.className = 'ans' + (a.right == null ? '' : a.right >= 0.5 ? ' ok' : ' bad');
    const text = String(a.pred || '–').replace(/\*\*|__|^#+\s*/gm, '');      // answers are plain text here, not markdown
    el.querySelector('span').innerHTML = esc(short(text, 420)) + (label ? `<small>${label}</small>` : '');
  };
  put('ansCtx', ctx, ctx.tokens ? `read ${kTok(ctx.tokens)} tokens: the whole conversation` : '');
  put('ansGraph', arm, arm.tokens ? `read ${kTok(arm.tokens)} tokens from the graph (${(arm.chosen || []).length} parts)` : '');
  $('ansGold').querySelector('span').textContent = q.gold;
  $('stRead').textContent = `${kTok(arm.tokens || 0)} tokens`;
  const parts = [...(arm.chosen || [])].sort((a, b) => a - b).map((i) => S.byId.get(i)).filter(Boolean);
  $('readLbl').textContent = `What the model read: ${parts.length} parts`;
  $('readList').innerHTML = parts.map((n) => `<div class="rd${n.gold ? ' gold' : ''}" data-id="${n.id}"><b>${esc(n.part.head || '')}</b> · ` +
    `<span class="who">${esc(n.part.who || '')}</span>: ${esc(short(n.part.text, 260))}</div>`).join('');
  $('readList').querySelectorAll('.rd').forEach((el) => { el.onclick = () => focus(S.byId.get(+el.dataset.id), true); });
}

boot();
