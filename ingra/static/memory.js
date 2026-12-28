const { ForceGraph3D, THREE } = window.IngraViz;
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const short = (s, n) => { s = String(s ?? '').replace(/\s+/g, ' ').trim(); return s.length > n ? s.slice(0, n - 1) + '…' : s; };
const kTok = (n) => (n >= 10000 ? Math.round(n / 1000) + 'k' : n >= 1000 ? (n / 1000).toFixed(1) + 'k' : String(n || 0));
const INK = '#16170f', PICK = '#1f8f3e';
const WHO = { user: '#59d478', assistant: '#ffd43b' };
const BASE = 0.65;
const S = { nodes: [], links: [], byId: new Map(), hover: null, sending: false, characters: 0 };
const V = {};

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
    new THREE.MeshBasicMaterial({ color: n.color, transparent: true, opacity: BASE, depthWrite: false }));
  grp.add(ring); grp.add(disc);
  n.__disc = disc; n.__ring = ring;
  return grp;
}


function look(n) {
  if (!n.__disc) return;
  n.__disc.material.opacity = n.pick || S.hover === n ? 1 : BASE;
  n.__ring.material.opacity = n.pick ? 1 : 0;
  n.__ring.material.color.set(PICK);
}

function hover(n) {
  const prev = S.hover;
  S.hover = n || null;
  if (prev) look(prev);
  if (n) { look(n); tip(n); } else $('tip').style.display = 'none';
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

function say(who, text, note) {
  $('liveLog').insertAdjacentHTML('beforeend', `<div class="lm ${who}">${esc(text)}${note ? `<small>${esc(note)}</small>` : ''}</div>`);
  $('liveLog').scrollTop = 1e9;
}

function step(k) { document.querySelectorAll('.step').forEach((el) => el.classList.toggle('on', +el.dataset.step === k)); }

function appendParts(data) {
  for (const p of data.parts) {
    const prev = S.nodes.at(-1);
    const node = { id: p.i, part: p, color: WHO[p.who] || INK, r: 1.6 + Math.min(4.5, Math.sqrt(p.text.length) / 9) };
    S.nodes.push(node);
    S.byId.set(p.i, node);
    S.characters += p.text.length;
    if (prev && prev.part.session === p.session) S.links.push({ source: prev.id, target: p.i, kind: 'next' });
    for (const [j] of data.similar[p.i] || []) {
      if (j < p.i) S.links.push({ source: p.i, target: j, kind: 'similar' });
    }
  }
  $('stConv').textContent = data.turns + ' turns';
  $('stCtx').textContent = '~' + kTok(Math.ceil(S.characters / 3.3)) + ' tokens';
  V.g.graphData({ nodes: S.nodes, links: S.links });
  if (S.nodes.length && S.nodes.length === data.parts.length) {
    setTimeout(() => V.g.zoomToFit(500, Math.min(115, $('viz').clientWidth * 0.18)), 600);
  }
}

function showRead(ids) {
  const read = new Set(ids);
  $('readList').replaceChildren();
  $('readLbl').textContent = 'History in the latest prompt · ' + read.size;
  for (const n of S.nodes) {
    n.pick = read.has(n.id);
    look(n);
    if (!n.pick) continue;
    const el = document.createElement('button');
    el.className = 'rd';
    el.textContent = n.part.who + ' · ' + short(n.part.text, 260);
    el.onclick = () => focus(n, true);
    $('readList').append(el);
  }
}

async function send() {
  const input = $('liveIn');
  const message = input.value.trim();
  if (!message || S.sending || $('liveSend').disabled) return;
  S.sending = true;
  $('liveSend').disabled = true;
  input.disabled = true;
  step(2);
  $('liveMeta').textContent = 'Reading the graph…';
  try {
    const response = await fetch('/api/chat', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message, conversation: 'you' })
    });
    if (!response.ok) throw new Error('Chat failed');
    const data = await response.json();
    input.value = '';
    say('user', message);
    const sent = data.prompt_tokens.reduce((a, b) => a + b, 0);
    say('bot', data.reply, data.read.length + ' passages from history');
    $('stRead').textContent = '~' + kTok(sent) + ' tokens';
    $('liveMeta').textContent = data.sec + ' s · token counts estimated from text length';
    appendParts(data);
    showRead(data.read);
    step(3);
  } catch (e) {
    $('liveMeta').textContent = 'Could not complete the request. Check the reader and local server logs.';
  } finally {
    S.sending = false;
    input.disabled = false;
    $('liveSend').disabled = false;
    input.focus();
  }
}

async function boot() {
  initViz();
  step(1);
  const response = await fetch('/api/conversation?name=you', { cache: 'no-store' });
  if (!response.ok) throw new Error('Could not load history');
  const data = await response.json();
  appendParts(data);
  for (const p of data.parts) say(p.who === 'user' ? 'user' : 'bot', p.text);
  $('liveSend').disabled = false;
  $('liveSend').onclick = send;
  $('liveIn').onkeydown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
  };
}

boot().catch(() => {
  $('liveMeta').textContent = 'Could not open the local graph. Check WebGL, E5-small and your server logs.';
});
