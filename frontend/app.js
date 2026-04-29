// app.js - state, view routing, and motion orchestration for the
// ATLAS / 11 console. Vanilla JS, no framework. ES modules.

import {
  PIPELINE_METRICS, AGENTS, CATEGORIES_F1, COOCCURRENCE,
  ASSOCIATION_RULES, CONFUSABLE_PAIRS, ROLES, buildCandidates,
  TOP_SKILLS_PER_CATEGORY,
} from './data.js';

const $  = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const state = {
  view: 'dashboard',
  role: ROLES[0],
  candidates: [],
  selectedId: null,
};

// =========================================================================
// Lucide icon set (inline SVG, kept tiny)
// =========================================================================
const I = {
  cpu:        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 15h3M1 9h3M1 15h3"/></svg>',
  filter:     '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/></svg>',
  network:    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="12" cy="5" r="2"/><circle cx="5" cy="19" r="2"/><circle cx="19" cy="19" r="2"/><path d="M12 7v3l-5 7M12 10l5 7"/></svg>',
  layers:     '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
  scale:      '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M5 17h14M7 17V7l5-3 5 3v10"/><path d="M12 4v13"/></svg>',
  alert:      '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
  close:      '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>',
  chev:       '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"/></svg>',
  bias:       '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="12" cy="12" r="10"/><path d="M2 12h20M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>',
  signal:     '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M2 18h2M7 18v-4M12 18V8M17 18v-7M22 18v-2"/></svg>',
};
const ICON = { parser: I.filter, extractor: I.network, screener: I.cpu, miner: I.layers };

// =========================================================================
// Routing
// =========================================================================
function setView(view) {
  state.view = view;
  $$('.tab').forEach(t => t.setAttribute('aria-current', t.dataset.view === view ? 'page' : 'false'));
  $$('.view').forEach(v => v.classList.toggle('is-active', v.id === `view-${view}`));
  if (view === 'mining')   ensureMiningRendered();
  if (view === 'pipeline') ensurePipelineRendered();
  initialReveal(`#view-${view}`);
}

function initRouter() {
  $$('.tab').forEach(tab => {
    tab.addEventListener('click', (e) => {
      e.preventDefault();
      setView(tab.dataset.view);
    });
  });
}

// =========================================================================
// Dashboard - candidate list + profile
// =========================================================================
function renderRoleSwitch() {
  const root = $('#role-switch');
  root.innerHTML = ROLES.map(r => `
    <button class="role-pill" data-code="${r.code}" aria-pressed="${r.code === state.role.code}">
      ${r.code}
    </button>
  `).join('');
  root.addEventListener('click', (e) => {
    const btn = e.target.closest('.role-pill');
    if (!btn) return;
    state.role = ROLES.find(r => r.code === btn.dataset.code);
    state.candidates = buildCandidates(state.role);
    state.selectedId = state.candidates[0].id;
    $$('.role-pill').forEach(p => p.setAttribute('aria-pressed', p.dataset.code === state.role.code));
    renderHeader();
    renderCandidateList(true);
    renderProfile();
    renderDistribution();
  });
}

function renderHeader() {
  $('#role-label').textContent = state.role.label;
  $('#role-code').textContent  = state.role.code;
  const sec = $('#role-label-2');
  if (sec) sec.textContent = state.role.label;
}

function renderCandidateList(animate = true) {
  const root = $('#candidate-list');
  root.innerHTML = state.candidates.map((c, i) => {
    const matched = c.skills.filter(s => c.requiredSkills.includes(s)).length;
    const flag = c.flags.length ? `<span class="flag">${I.signal} ${c.flags.length}</span>` : '';
    const score = Math.round(c.score * 100);
    const colorMix = `color-mix(in oklch, var(--accent) ${score}%, var(--warning))`;
    return `
      <button class="candidate" data-id="${c.id}"
        style="--bar-w: ${score}%; --bar-color: ${colorMix}; --bar-delay: ${500 + i * 30}ms;">
        <div class="candidate-head">
          <span class="candidate-marker" aria-hidden="true"></span>
          <span class="candidate-name">${c.name}</span>
          <span class="candidate-id">${c.id}</span>
        </div>
        <span class="candidate-score num">${c.score.toFixed(2)}</span>
        <span class="candidate-cat">${c.predictedCategory}${flag}</span>
        <span class="candidate-bar"></span>
      </button>
    `;
  }).join('');
  root.addEventListener('click', onCandidateClick, { once: false });
  if (animate) {
    requestAnimationFrame(() => {
      $$('.candidate', root).forEach(c => c.classList.add('is-mounted'));
    });
  }
  setSelected(state.selectedId);
  $('#candidate-count').textContent = state.candidates.length.toString().padStart(3, '0');
}

function onCandidateClick(e) {
  const c = e.target.closest('.candidate');
  if (!c) return;
  state.selectedId = c.dataset.id;
  setSelected(state.selectedId);
  swapProfile();
}

function setSelected(id) {
  $$('.candidate').forEach(el => el.classList.toggle('is-selected', el.dataset.id === id));
}

function getSelected() {
  return state.candidates.find(c => c.id === state.selectedId) || state.candidates[0];
}

function swapProfile() {
  const profile = $('#profile');
  profile.classList.add('is-swapping');
  setTimeout(() => {
    renderProfile();
    profile.classList.remove('is-swapping');
  }, 160);
}

function renderProfile() {
  const c = getSelected();
  if (!c) return;

  $('#profile-name').textContent = c.name;
  $('#profile-id').textContent   = c.id;
  $('#profile-cat').textContent  = c.predictedCategory;

  const valueEl = $('#match-value');
  const prevScore = parseFloat(valueEl.textContent) || 0;
  tickNumber(valueEl, prevScore, c.score, 600, v => v.toFixed(2));
  triggerShimmer(valueEl);
  $('#match-pct').textContent    = `${Math.round(c.score * 100)}%`;

  const delta = (c.score - 0.5).toFixed(2);
  const deltaEl = $('#match-delta');
  deltaEl.textContent = (c.score > 0.5 ? '+' : '') + delta + ' vs req';
  deltaEl.style.color = c.score > 0.5 ? 'var(--success)' : 'var(--warning)';

  // skills grid: required skills first marked match/gap, then extras
  const required = c.requiredSkills;
  const skillSet = new Set(c.skills);
  const skillsHtml = [
    ...required.map(s => ({ s, state: skillSet.has(s) ? 'match' : 'gap' })),
    ...c.skills.filter(s => !required.includes(s)).map(s => ({ s, state: 'neutral' })),
  ].map(({ s, state }) => `<span class="skill" data-state="${state}">${s}</span>`).join('');
  $('#skill-grid').innerHTML = skillsHtml;

  // agent breakdown
  const rowsHtml = AGENTS.map((a, i) => {
    const v = c.agentScores[a.id] ?? 0.7;
    return `
      <div class="agent-row" style="--bar-w: ${Math.round(v * 100)}%; --bar-delay: ${i * 40}ms;">
        <span class="name"><code>${a.code}</code> ${a.name}</span>
        <span class="bar"></span>
        <span class="val num">${v.toFixed(2)}</span>
      </div>
    `;
  }).join('');
  $('#agent-rows').innerHTML = rowsHtml;
  requestAnimationFrame(() => {
    $$('.agent-row').forEach(r => r.classList.add('is-mounted'));
  });

  // bias flags
  const flagsRoot = $('#flag-list');
  if (!c.flags.length) {
    flagsRoot.innerHTML = `<p class="flag-empty"><span class="ok">CLEAR</span> No bias signals exceeded threshold for this candidate.</p>`;
  } else {
    flagsRoot.innerHTML = c.flags.map(f => `
      <div class="flag-item">
        <span class="label">${f.label}</span>
        <span class="severity num">${(f.severity * 100).toFixed(0)}%</span>
        <span class="meter" style="--w: ${(f.severity * 100).toFixed(0)}%;"></span>
      </div>
    `).join('');
  }

  // populate strip-level bias alert from highest severity
  const top = [...c.flags].sort((a, b) => b.severity - a.severity)[0];
  setBiasStrip(top);

  $('#profile-meta-time').textContent = formatTime(c.submittedAt);
  $('#profile-meta-runtime').textContent = `${c.pipelineRunMs}ms`;
}

function formatTime(iso) {
  const d = new Date(iso);
  return d.toISOString().slice(0, 16).replace('T', ' ');
}

// =========================================================================
// Right column - skill distribution
// =========================================================================
function renderDistribution() {
  const root = $('#distribution');
  const cat = state.role.category;
  const top = TOP_SKILLS_PER_CATEGORY[cat] || [];
  // synthesize demand frequencies (deterministic)
  const totals = top.map((s, i) => ({ s, n: 240 - i * 18 - (i % 3) * 11 }));
  const max = Math.max(...totals.map(t => t.n));

  root.innerHTML = totals.map((t, i) => {
    const pct = Math.round((t.n / max) * 100);
    return `
      <div class="dist-row" style="--bar-w: ${pct}%; --bar-delay: ${700 + i * 40}ms;">
        <span class="label">${t.s}</span>
        <span class="val num">${t.n}</span>
        <span class="bar"></span>
      </div>
    `;
  }).join('');
  requestAnimationFrame(() => {
    $$('.dist-row').forEach(r => r.classList.add('is-mounted'));
  });

  // gauge
  const ringFill = $('#gauge-ring-fill');
  const total = state.candidates.length;
  const matchedAtThreshold = state.candidates.filter(c => c.score >= 0.6).length;
  const ratio = matchedAtThreshold / total;
  $('#gauge-num').textContent = matchedAtThreshold.toString().padStart(2, '0');
  $('#gauge-total').textContent = `/ ${total}`;
  // circumference = 2 * pi * r where r = 28
  const C = 2 * Math.PI * 28;
  ringFill.setAttribute('stroke-dasharray', C);
  ringFill.setAttribute('stroke-dashoffset', C);
  setTimeout(() => {
    ringFill.setAttribute('stroke-dashoffset', (C * (1 - ratio)).toFixed(2));
  }, 900);
}

// =========================================================================
// Pipeline status strip + agent chips
// =========================================================================
function renderAgentChips() {
  const root = $('#agent-chips');
  root.innerHTML = AGENTS.map(a => `
    <span class="agent-chip" data-status="${a.status}">
      <span class="agent-led"></span>
      <span class="code">${a.code}</span>
      <span class="name">${a.name}</span>
      <span class="ms">${a.lastRunMs}ms</span>
    </span>
  `).join('');
  $('#last-run').textContent = formatTime(PIPELINE_METRICS.lastRun) + 'Z';
  $('#run-count').textContent = AGENTS.filter(a => a.status === 'active').length.toString();
  $('#total-agents').textContent = AGENTS.length.toString();
}

function setBiasStrip(flag) {
  const strip = $('#bias-strip');
  if (!flag) {
    strip.classList.remove('is-visible');
    return;
  }
  $('#bias-label').textContent = flag.type.replace(/_/g, ' ');
  $('#bias-text').textContent  = flag.label;
  $('#bias-meter').style.setProperty('--w', `${(flag.severity * 100).toFixed(0)}%`);
  $('#bias-severity').textContent = `${(flag.severity * 100).toFixed(0)}%`;
  requestAnimationFrame(() => strip.classList.add('is-visible'));
}

// =========================================================================
// Drawer (logs)
// =========================================================================
function renderLogs() {
  const lines = [
    ['17:41:08', 'info', 'pipeline start', { run: 'r-2026-04-27', mode: 'full' }],
    ['17:41:09', 'ok',   'P-01 complete', { rows: 2483, dropped: 1, ms: 1240 }],
    ['17:41:12', 'ok',   'S-02 complete', { extracted: 17_142, fallback: 1669 }],
    ['17:41:21', 'info', 'C-03 grid', { C: '0.1,1.0,10.0', best: 10.0 }],
    ['17:41:29', 'warn', 'C-03 BPO recall=0.000', { support: 3 }],
    ['17:41:30', 'ok',   'C-03 complete', { macro_f1: 0.690, top3: 0.925 }],
    ['17:41:32', 'ok',   'M-04 complete', { pairs: 25, gap_examples: 5 }],
    ['17:41:32', 'info', 'pipeline end', { total_ms: 24_080 }],
  ];
  $('#log').innerHTML = lines.map(([ts, lvl, msg, meta]) => {
    const kv = Object.entries(meta).map(([k, v]) =>
      `<span class="key">${k}</span>=<span class="val">${typeof v === 'string' ? `"${v}"` : v}</span>`
    ).join(' ');
    return `<span class="ts">${ts}</span> <span class="lvl-${lvl}">${lvl.toUpperCase().padEnd(4, ' ')}</span> ${msg}  ${kv}`;
  }).join('\n');
}

function initDrawer() {
  const drawer = $('#drawer');
  $('#drawer-tab').addEventListener('click', () => drawer.classList.toggle('is-open'));
}

// =========================================================================
// Mining view
// =========================================================================
let miningRendered = false;
function ensureMiningRendered() {
  if (miningRendered) return;
  miningRendered = true;
  renderHeatmap();
  renderCluster();
  renderHistogram();
  renderRules();
}

const HEATMAP_SKILLS = [
  'communication', 'training', 'leadership', 'excel', 'marketing',
  'compliance', 'project management', 'accounting', 'tax', 'payroll',
  'recruiting', 'python', 'sql', 'docker', 'kubernetes',
];

function renderHeatmap() {
  const root = $('#heatmap');
  const skills = HEATMAP_SKILLS;
  const N = skills.length;
  const lookup = new Map();
  for (const [a, b, c] of COOCCURRENCE) {
    lookup.set(`${a}|${b}`, c);
    lookup.set(`${b}|${a}`, c);
  }
  const max = Math.max(...COOCCURRENCE.map(x => x[2]));

  // header row with rotated labels
  const header = `
    <div class="row" style="--n: ${N};">
      <span class="axis"></span>
      ${skills.map(s => `<span class="axis col-axis">${s}</span>`).join('')}
    </div>
  `;
  const rows = skills.map((rs, r) => {
    const cells = skills.map((cs, c) => {
      const count = lookup.get(`${rs}|${cs}`) || 0;
      const w = count / max;
      return `<span class="cell" style="--w: ${w.toFixed(2)};" data-row="${r}" data-col="${c}">
        ${count > 0 ? `<span class="tip">${rs} × ${cs} = <strong>${count}</strong></span>` : ''}
      </span>`;
    }).join('');
    return `<div class="row" style="--n: ${N};">
      <span class="axis">${rs}</span>${cells}
    </div>`;
  }).join('');
  root.innerHTML = header + rows;

  // staggered cell reveal on view enter
  setTimeout(() => {
    $$('.heatmap .cell', root).forEach((cell, i) => {
      const r = parseInt(cell.dataset.row, 10);
      setTimeout(() => cell.classList.add('is-mounted'), r * 30 + (i % N) * 4);
    });
  }, 60);
}

function renderCluster() {
  const root = $('#cluster');
  const nodes = [
    { s: 'communication', x: 50, y: 48, prom: 1, w: 1 },
    { s: 'training',      x: 56, y: 32, prom: 1, w: 0.95 },
    { s: 'leadership',    x: 34, y: 54, prom: 1, w: 0.88 },
    { s: 'excel',         x: 64, y: 60, prom: 0, w: 0.78 },
    { s: 'marketing',     x: 70, y: 40, prom: 0, w: 0.65 },
    { s: 'compliance',    x: 26, y: 36, prom: 0, w: 0.62 },
    { s: 'project mgmt',  x: 18, y: 64, prom: 0, w: 0.58 },
    { s: 'accounting',    x: 78, y: 70, prom: 0, w: 0.5 },
    { s: 'recruiting',    x: 14, y: 22, prom: 0, w: 0.45 },
    { s: 'python',        x: 86, y: 28, prom: 0, w: 0.42 },
    { s: 'sql',           x: 88, y: 50, prom: 0, w: 0.38 },
    { s: 'docker',        x: 86, y: 76, prom: 0, w: 0.32 },
    { s: 'autocad',       x: 8,  y: 50, prom: 0, w: 0.28 },
    { s: 'figma',         x: 44, y: 80, prom: 0, w: 0.26 },
    { s: 'tax',           x: 76, y: 18, prom: 0, w: 0.30 },
  ];

  // Connection layer (SVG)
  const links = [
    [0, 1], [0, 2], [0, 3], [1, 2], [1, 4], [2, 5], [2, 6],
    [3, 7], [4, 14], [5, 6], [9, 10], [9, 11], [3, 8], [13, 6],
    [10, 11], [4, 0], [1, 7], [5, 0], [6, 5],
  ];
  const linkPaths = links.map(([a, b]) => {
    const A = nodes[a], B = nodes[b];
    return `<path d="M ${A.x}% ${A.y}% Q ${(A.x + B.x) / 2}% ${(A.y + B.y) / 2 - 4}% ${B.x}% ${B.y}%"/>`;
  }).join('');
  root.innerHTML = `
    <svg class="cluster-link" preserveAspectRatio="none">${linkPaths}</svg>
    ${nodes.map((n, i) => `
      <span class="cluster-node" data-prom="${n.prom}"
        style="left:${n.x}%; top:${n.y}%; font-size:${10 + n.w * 4}px;"
        data-i="${i}">${n.s}</span>
    `).join('')}
  `;
  setTimeout(() => {
    root.classList.add('is-mounted');
    $$('.cluster-node', root).forEach((node, i) => {
      setTimeout(() => node.classList.add('is-mounted'), i * 60);
    });
  }, 80);
}

function renderHistogram() {
  const root = $('#histogram');
  const data = COOCCURRENCE.slice(0, 12);
  const max = data[0][2];
  root.innerHTML = data.map((row, i) => {
    const pct = Math.round((row[2] / max) * 100);
    return `
      <div class="hist-row" style="--bar-w: ${pct}%; --bar-delay: ${i * 40}ms;">
        <span class="label">${row[0]} × ${row[1]}</span>
        <span class="bar"></span>
        <span class="val num">${row[2]}</span>
      </div>
    `;
  }).join('');
}

function renderRules() {
  const root = $('#rules tbody');
  root.innerHTML = ASSOCIATION_RULES.map(r => `
    <tr>
      <td class="rule">IF <strong>${r.antecedent}</strong> <span class="op">⇒</span> <strong>${r.consequent}</strong></td>
      <td class="num">${r.support.toFixed(3)}</td>
      <td class="num">${r.confidence.toFixed(2)}</td>
      <td class="num" style="color: ${r.lift > 4 ? 'var(--success)' : 'var(--text-primary)'}">${r.lift.toFixed(2)}</td>
    </tr>
  `).join('');
}

// =========================================================================
// Pipeline view
// =========================================================================
let pipelineRendered = false;
function ensurePipelineRendered() {
  if (pipelineRendered) return;
  pipelineRendered = true;
  renderPipelineCanvas();
  renderPipelineDetails();
  renderConfusable();
}

function renderPipelineCanvas() {
  const root = $('#pipeline-canvas');
  const nodes = AGENTS.map(a => `
    <div class="pipeline-node" data-status="${a.status}">
      <div class="node-ring">${ICON[a.id] || I.cpu}</div>
      <div class="node-label">${a.name}</div>
      <div class="node-code">${a.code} · ${a.lastRunMs}ms</div>
      <div class="node-stats">
        <span><span class="v num">${a.throughput.toLocaleString()}</span> ROWS</span>
        <span><span class="v num">${a.confidence.toFixed(3)}</span> CONF</span>
      </div>
    </div>
  `).join('');
  // SVG flow lines drawn between nodes (4 nodes => 3 connections)
  const flow = `
    <svg class="pipeline-flow" preserveAspectRatio="none" viewBox="0 0 100 100">
      <path class="active" d="M 16 30 C 27 30, 27 30, 38 30"/>
      <path class="active" style="animation-delay: 250ms"   d="M 41 30 C 52 30, 52 30, 63 30"/>
      <path class="active" style="animation-delay: 500ms"   d="M 66 30 C 77 30, 77 30, 88 30"/>
    </svg>
    ${nodes}
  `;
  root.innerHTML = flow;
}

function renderPipelineDetails() {
  // Left card: model leaderboard
  const m = $('#detail-models tbody');
  m.innerHTML = PIPELINE_METRICS.models.map(model => `
    <tr>
      <td>${model.name.replace(/_/g, ' ')}</td>
      <td class="num">${model.macroF1.toFixed(3)}</td>
      <td class="num">${(model.accuracy * 100).toFixed(1)}%</td>
      <td class="num">${model.top3 ? (model.top3 * 100).toFixed(1) + '%' : '—'}</td>
    </tr>
  `).join('');

  // Right card: per-category F1 (top + bottom slice)
  const c = $('#detail-categories');
  const top5 = CATEGORIES_F1.slice(0, 5);
  const bot5 = CATEGORIES_F1.slice(-5);
  const renderRow = ([cat, f1]) => `
    <div class="detail-row">
      <span class="k">${cat}</span>
      <span class="v">${f1.toFixed(3)}</span>
    </div>
  `;
  c.innerHTML = `
    <h3>F1 BY CATEGORY · TOP / BOTTOM</h3>
    <div class="detail-rows">${top5.map(renderRow).join('')}</div>
    <div class="detail-rows" style="margin-top: var(--s-4); border-top: 1px solid var(--border-faint); padding-top: var(--s-4);">${bot5.map(renderRow).join('')}</div>
  `;
}

function renderConfusable() {
  const root = $('#confuse-grid');
  root.innerHTML = CONFUSABLE_PAIRS.map(p => `
    <div class="confuse">
      <span class="pair">${p.a}<span class="x">×</span>${p.b}</span>
      <span class="err num">${p.errors}</span>
    </div>
  `).join('');
}

// =========================================================================
// Number tick + shimmer (data-refresh micro-animations)
// =========================================================================
function tickNumber(el, from, to, duration, format) {
  if (!el) return;
  const start = performance.now();
  const ease = (t) => 1 - Math.pow(1 - t, 4); // ease-out-quart
  function frame(now) {
    const t = Math.min(1, (now - start) / duration);
    const v = from + (to - from) * ease(t);
    el.textContent = format(v);
    if (t < 1) requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

function triggerShimmer(el) {
  if (!el) return;
  el.classList.remove('shimmer');
  // force reflow so animation re-runs
  void el.offsetWidth;
  el.classList.add('shimmer');
  setTimeout(() => el.classList.remove('shimmer'), 1000);
}

// =========================================================================
// Reveal-on-scroll for section blocks
// =========================================================================
const observer = new IntersectionObserver((entries) => {
  for (const e of entries) {
    if (e.isIntersecting) {
      e.target.classList.add('is-shown');
      observer.unobserve(e.target);
    }
  }
}, { threshold: 0.15, rootMargin: '0px 0px -60px 0px' });

function initialReveal(rootSel) {
  $$('.reveal', $(rootSel)).forEach((el, i) => {
    el.style.transitionDelay = `${i * 60}ms`;
    observer.observe(el);
  });
}

// =========================================================================
// Bias dismiss
// =========================================================================
function initBiasDismiss() {
  $('#bias-dismiss').addEventListener('click', () => {
    $('#bias-strip').classList.remove('is-visible');
  });
}

// =========================================================================
// Help panel + first-visit hint
// =========================================================================
const HELP_SEEN_KEY = 'atlas11.help.dismissed.v1';

function openHelp() {
  $('#help-panel').classList.add('is-open');
  $('#help-panel').setAttribute('aria-hidden', 'false');
  const scrim = $('#help-scrim');
  scrim.hidden = false;
  requestAnimationFrame(() => scrim.classList.add('is-shown'));
}

function closeHelp() {
  $('#help-panel').classList.remove('is-open');
  $('#help-panel').setAttribute('aria-hidden', 'true');
  const scrim = $('#help-scrim');
  scrim.classList.remove('is-shown');
  setTimeout(() => { scrim.hidden = true; }, 240);
}

function isHelpOpen() { return $('#help-panel').classList.contains('is-open'); }

function initHelp() {
  $('#help-button').addEventListener('click', () => isHelpOpen() ? closeHelp() : openHelp());
  $('#help-close').addEventListener('click', closeHelp);
  $('#help-scrim').addEventListener('click', closeHelp);
}

function initFirstHint() {
  if (localStorage.getItem(HELP_SEEN_KEY)) return;
  const hint = $('#first-hint');
  hint.classList.add('is-visible');
  $('#hint-close').addEventListener('click', () => {
    hint.classList.remove('is-visible');
    localStorage.setItem(HELP_SEEN_KEY, '1');
  });
  $('#hint-tour').addEventListener('click', () => {
    hint.classList.remove('is-visible');
    localStorage.setItem(HELP_SEEN_KEY, '1');
    startTour();
  });
  // auto-dismiss after 12s if untouched
  setTimeout(() => {
    if (hint.classList.contains('is-visible')) {
      hint.classList.remove('is-visible');
      localStorage.setItem(HELP_SEEN_KEY, '1');
    }
  }, 12000);
}

// =========================================================================
// Tour
// =========================================================================
const TOUR_STEPS = [
  {
    selector: '.status-strip nav',
    title: 'Three views',
    body: 'Switch between Dashboard (per-candidate review), Mining (population-level skill analysis), and Pipeline (agent health and model leaderboard).',
    placement: 'bottom',
  },
  {
    selector: '.pipeline-row',
    title: 'Live agent status',
    body: 'Each chip is one of the four agents. Pulsing teal LED = currently running. Idle green = healthy. Numbers on the right are headline metrics across the latest run.',
    placement: 'bottom',
  },
  {
    selector: '#role-switch',
    title: 'Pick a target role',
    body: 'Each pill is a job requisition (mono code = role ID). The candidate list re-ranks against the role you select. Try clicking a different pill.',
    placement: 'right',
  },
  {
    selector: '.candidate-list .candidate:nth-child(2)',
    title: 'Click to inspect a candidate',
    body: 'The bar shades teal at high match, amber at low. Click any row to load that candidate into the center profile. Score number at the right is the model confidence.',
    placement: 'right',
  },
  {
    selector: '#skill-grid',
    title: 'Skills grid',
    body: 'Teal pills with a dot = required and present. Amber = required and missing (gap). Neutral grey = bonus skills the candidate has that the role does not require.',
    placement: 'top',
  },
  {
    selector: '#drawer-tab',
    title: 'Agent log drawer',
    body: 'Click §04 at the bottom to expand the live agent output stream. Useful when you want to see what each agent emitted for the active run.',
    placement: 'top',
  },
];

let tourIdx = 0;

function startTour() {
  setView('dashboard');
  tourIdx = 0;
  $('#tour').setAttribute('aria-hidden', 'false');
  $('#tour').classList.add('is-active');
  showTourStep(0);
}

function endTour() {
  $('#tour').classList.remove('is-active');
  $('#tour').setAttribute('aria-hidden', 'true');
}

function showTourStep(i) {
  const step = TOUR_STEPS[i];
  if (!step) return endTour();
  const target = document.querySelector(step.selector);
  if (!target) return showTourStep(i + 1);

  const r = target.getBoundingClientRect();
  const frame = $('#tour-frame');
  Object.assign(frame.style, {
    top:    (r.top - 6) + 'px',
    left:   (r.left - 6) + 'px',
    width:  (r.width + 12) + 'px',
    height: (r.height + 12) + 'px',
  });

  $('#tour-step').textContent  = `${String(i + 1).padStart(2, '0')} / ${String(TOUR_STEPS.length).padStart(2, '0')}`;
  $('#tour-title').textContent = step.title;
  $('#tour-body').textContent  = step.body;

  // place the card relative to placement
  const card = $('#tour-card');
  const cw = 360, ch = card.offsetHeight || 200;
  const margin = 16;
  let top, left;
  if (step.placement === 'right' && r.right + cw + margin < window.innerWidth) {
    top  = Math.max(16, r.top);
    left = r.right + margin;
  } else if (step.placement === 'top' && r.top - ch - margin > 16) {
    top  = r.top - ch - margin;
    left = Math.min(window.innerWidth - cw - 16, Math.max(16, r.left));
  } else {
    // default: bottom
    top  = r.bottom + margin;
    left = Math.min(window.innerWidth - cw - 16, Math.max(16, r.left));
    if (top + ch + 16 > window.innerHeight) top = r.top - ch - margin;
  }
  card.style.top  = top  + 'px';
  card.style.left = left + 'px';
  $('#tour-prev').disabled = (i === 0);
  $('#tour-next').textContent = i === TOUR_STEPS.length - 1 ? 'Finish' : 'Next →';
  tourIdx = i;
}

function initTour() {
  $('#tour-skip').addEventListener('click', endTour);
  $('#tour-prev').addEventListener('click', () => showTourStep(tourIdx - 1));
  $('#tour-next').addEventListener('click', () => {
    if (tourIdx >= TOUR_STEPS.length - 1) endTour();
    else showTourStep(tourIdx + 1);
  });
  window.addEventListener('resize', () => {
    if ($('#tour').classList.contains('is-active')) showTourStep(tourIdx);
  });
}

// =========================================================================
// Keyboard shortcuts
// =========================================================================
function initKeyboard() {
  document.addEventListener('keydown', (e) => {
    // Ignore inside text fields
    if (e.target.matches('input, textarea, [contenteditable="true"]')) return;
    const tourActive = $('#tour').classList.contains('is-active');

    if (e.key === '?' || (e.shiftKey && e.key === '/')) {
      e.preventDefault();
      isHelpOpen() ? closeHelp() : openHelp();
    } else if (e.key === 'Escape') {
      if (tourActive) endTour();
      else if (isHelpOpen()) closeHelp();
    } else if (tourActive && (e.key === 'ArrowRight' || e.key === ' ')) {
      e.preventDefault();
      if (tourIdx >= TOUR_STEPS.length - 1) endTour();
      else showTourStep(tourIdx + 1);
    } else if (tourActive && e.key === 'ArrowLeft') {
      e.preventDefault();
      showTourStep(tourIdx - 1);
    } else if (!isHelpOpen() && !tourActive) {
      if (e.key === '1') setView('dashboard');
      else if (e.key === '2') setView('mining');
      else if (e.key === '3') setView('pipeline');
      else if (e.key === 'l' || e.key === 'L') $('#drawer').classList.toggle('is-open');
      else if ((e.key === 'ArrowDown' || e.key === 'ArrowUp') && state.view === 'dashboard') {
        e.preventDefault();
        const idx = state.candidates.findIndex(c => c.id === state.selectedId);
        const next = e.key === 'ArrowDown' ? idx + 1 : idx - 1;
        if (next >= 0 && next < state.candidates.length) {
          state.selectedId = state.candidates[next].id;
          setSelected(state.selectedId);
          swapProfile();
          // ensure visible
          const el = document.querySelector(`.candidate[data-id="${state.selectedId}"]`);
          if (el) el.scrollIntoView({ block: 'nearest' });
        }
      }
    }
  });
}

// =========================================================================
// Boot
// =========================================================================
function boot() {
  state.candidates = buildCandidates(state.role);
  state.selectedId = state.candidates[0].id;

  initRouter();
  renderHeader();
  renderRoleSwitch();
  renderCandidateList(true);
  renderProfile();
  renderDistribution();
  renderAgentChips();
  renderLogs();
  initDrawer();
  initBiasDismiss();
  initHelp();
  initTour();
  initKeyboard();
  initFirstHint();
  setView('dashboard');
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', boot);
} else {
  boot();
}
