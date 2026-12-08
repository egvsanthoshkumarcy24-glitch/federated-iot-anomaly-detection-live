const $ = (s) => document.querySelector(s);
const { esc, num, pct, fix, short, errorText, statBar, splitBar, drawLineChart, drawConnectors, COLORS, ICONS } = window.UI;
const COMPANIES = ['A', 'B', 'C'];
const uploadRoot = $('#companyUploads');

let readyCount = 0;
let training = false;
let lastStatusJson = '';
let historyRuns = [];
let activeRun = null;
let flowRound = null;
let capRequest = Promise.resolve();

$('#trainIcon').innerHTML = ICONS.arrow;

for (const company of COMPANIES) {
  uploadRoot.insertAdjacentHTML('beforeend', `
    <div class="upload-card" id="card-${company}">
      <div class="upload-head">
        <div class="upload-id"><span class="avatar">${company}</span><strong>Company ${company}</strong></div>
        <span class="badge idle" id="badge-${company}">Empty</span>
      </div>
      <div class="upload-meta" id="meta-${company}">No file selected</div>
      <div class="upload-actions">
        <label class="btn btn-ghost btn-sm file-btn">
          <input id="file-${company}" type="file" accept=".csv,text/csv" />
          ${ICONS.upload}<span id="filelabel-${company}">Choose CSV</span>
        </label>
        <a class="link" href="/company/${company}" target="_blank" rel="noopener">Open Company ${company} page ${ICONS.external}</a>
      </div>
    </div>`);
}

async function refresh(withHistory = true) {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    $('#serverDot').parentElement.classList.add('online');
    $('#serverText').textContent = 'Server ready';
    const json = JSON.stringify(d);
    if (json !== lastStatusJson) {
      lastStatusJson = json;
      renderStatus(d);
    }
    if (withHistory) renderHistory();
  } catch (e) {
    $('#serverDot').parentElement.classList.remove('online');
    $('#serverText').textContent = 'Server unavailable';
  }
}

function renderStatus(d) {
  let count = 0;
  const ready = [];
  for (const company of COMPANIES) {
    const item = d.companies[company];
    const card = $(`#card-${company}`);
    const badge = $(`#badge-${company}`);
    if (item) {
      count++;
      ready.push(company);
      card.classList.add('ready');
      badge.textContent = 'Ready';
      badge.className = 'badge live';
      $(`#filelabel-${company}`).textContent = 'Replace CSV';
      $(`#navdot-${company}`).classList.add('on');
      $(`#meta-${company}`).innerHTML =
        `<span class="file-name">${esc(item.filename)}</span>` +
        `<span>${item.sampled_rows}/${item.source_rows} rows · ${item.benign} benign · ${item.attack} attack</span>` +
        `<span class="mono">SHA256 ${esc(short(item.source_sha256))}</span>`;
    } else {
      card.classList.remove('ready');
      badge.textContent = 'Empty';
      badge.className = 'badge idle';
      $(`#filelabel-${company}`).textContent = 'Choose CSV';
      $(`#navdot-${company}`).classList.remove('on');
      $(`#meta-${company}`).textContent = 'No file selected';
    }
  }
  readyCount = count;
  const capInput = $('#sampleCap');
  if (num(d.sample_cap) && document.activeElement !== capInput) capInput.value = d.sample_cap;
  if (d.sample_cap_limits) { capInput.min = d.sample_cap_limits.min; capInput.max = d.sample_cap_limits.max; }
  $('#trainBtn').disabled = count < 2 || training;
  $('#trainHint').textContent = count < 2
    ? 'Upload at least two companies to enable training.'
    : `Ready to train with Company ${ready.join(', ')}.`;

  renderKpis(d);
  renderDistribution(d.companies);
  if (d.active_run) renderRun(d.active_run);
  else renderNoActiveRun();
  renderCompanyDashboards(d.companies, d.active_run);
}

function renderKpis(d) {
  const items = Object.values(d.companies || {});
  const rows = items.reduce((s, i) => s + (i.rows || 0), 0);
  const attack = items.reduce((s, i) => s + (i.attack || 0), 0);
  const results = d.active_run?.company_results || [];
  const f1s = results.map((r) => r.metrics?.f1).filter(num);
  const meanF1 = f1s.length ? f1s.reduce((a, b) => a + b, 0) / f1s.length : null;
  const kpi = (value, label) => `<div class="kpi"><div class="kpi-value">${value}</div><div class="kpi-label">${label}</div></div>`;
  $('#kpis').innerHTML =
    kpi(`${items.length}<span>/3</span>`, 'Companies ready') +
    kpi(rows.toLocaleString(), 'Sampled rows') +
    kpi(rows ? pct(attack / rows) : '—', 'Attack share') +
    kpi(meanF1 === null ? '—' : pct(meanF1), 'Mean test F1');
}

async function upload(company) {
  const input = $(`#file-${company}`);
  if (!input.files[0]) return;
  // Make sure a just-edited sample cap reaches the server first; uploads use the server's cap.
  await capRequest;
  const fd = new FormData();
  fd.append('file', input.files[0]);
  const label = $(`#filelabel-${company}`);
  label.textContent = 'Uploading…';
  try {
    const r = await fetch(`/api/upload/${company}`, { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(errorText(d, 'Upload failed'));
    toast(`Company ${company} loaded`);
  } catch (e) {
    toast(e.message, 'error');
  } finally {
    // Clear so the same file can be selected again (e.g. after reset or a new sample cap).
    input.value = '';
    lastStatusJson = '';
    refresh();
  }
}

for (const company of COMPANIES) {
  $(`#file-${company}`).addEventListener('change', () => upload(company));
}

/* Validates numeric inputs against their min/max attributes; returns an error message or ''. */
function checkInput(el, label) {
  const v = Number(el.value);
  if (el.value === '' || !Number.isInteger(v)) return `${label} must be a whole number.`;
  if (el.min !== '' && v < Number(el.min)) return `${label} must be at least ${el.min}.`;
  if (el.max !== '' && v > Number(el.max)) return `${label} must be at most ${el.max}.`;
  return '';
}

$('#sampleCap').addEventListener('change', () => {
  const el = $('#sampleCap');
  const problem = checkInput(el, 'Sample cap');
  el.classList.toggle('invalid', !!problem);
  if (problem) { toast(problem, 'error'); return; }
  capRequest = (async () => {
    try {
      const r = await fetch('/api/sample-cap', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ sample_cap: Number(el.value) }) });
      const d = await r.json();
      if (!r.ok) throw new Error(errorText(d, 'Could not set sample cap'));
      const uploaded = Object.keys(d.companies || {});
      toast(d.resampled
        ? `Sample cap set to ${d.sample_cap}. Company ${uploaded.join(', ')} resampled; retrain to update results.`
        : `Sample cap set to ${d.sample_cap}.`);
    } catch (e) {
      toast(e.message, 'error');
    } finally {
      lastStatusJson = '';
      await refresh(false);
    }
  })();
});

function renderDistribution(companies) {
  const entries = Object.entries(companies || {});
  if (!entries.length) {
    $('#distributionGrid').innerHTML = '<div class="empty-card">Upload Company A, B, and optionally C to inspect distributions.</div>';
    return;
  }
  $('#distributionGrid').innerHTML = entries.map(([company, item]) => {
    const total = item.rows || 0;
    const benign = item.benign || 0;
    const attack = item.attack || 0;
    return `<article class="dist-card">
      <div class="dist-top"><span class="avatar sm">${company}</span><strong>Company ${company}</strong><span class="dist-total">${total.toLocaleString()} rows</span></div>
      ${splitBar(benign, attack)}
      <div class="dist-meta">
        <span><i class="lg-benign"></i>Benign <b>${benign.toLocaleString()}</b> <em>${total ? pct(benign / total, 0) : ''}</em></span>
        <span><i class="lg-attack"></i>Attack <b>${attack.toLocaleString()}</b> <em>${total ? pct(attack / total, 0) : ''}</em></span>
      </div>
    </article>`;
  }).join('');
}

function renderRun(run) {
  if (activeRun?.run_id !== run.run_id) flowRound = null;
  activeRun = run;
  $('#runTitle').textContent = `FedAvg run ${run.run_id}`;
  const badge = $('#runBadge');
  badge.textContent = 'Run complete';
  badge.className = 'badge live';

  $('#metricsGrid').innerHTML = run.company_results.map((r) => {
    const m = r.metrics || {};
    return `<article class="card metric-card">
      <div class="card-head">
        <div class="head-id"><span class="avatar">${esc(r.company)}</span><div><h3>Company ${esc(r.company)}</h3><p class="sub">${r.test_rows ?? '—'} test rows</p></div></div>
      </div>
      <div class="big">${pct(m.f1)}</div>
      <div class="big-label">F1 score</div>
      ${statBar('Precision', m.precision)}
      ${statBar('Recall', m.recall)}
      ${statBar('False positive rate', m.false_positive_rate, 'orange')}
      ${statBar('False negative rate', m.false_negative_rate, 'orange')}
      <div class="chip-row"><span class="chip">ROC-AUC <b>${fix(m.roc_auc)}</b></span><span class="chip">PR-AUC <b>${fix(m.pr_auc)}</b></span></div>
    </article>`;
  }).join('');

  $('#roundLog').innerHTML = flowCardHtml() + run.round_logs.map((r) => {
    const stages = (r.stage || 'broadcast -> local_training -> upload -> weighted_average -> redistribution')
      .split('->').map((s) => s.trim().replace(/_/g, ' '));
    const clients = Object.entries(r.clients || {}).map(([company, c]) => `
      <article class="sub-card">
        <div class="head-id"><span class="avatar sm">${esc(company)}</span><div><strong>Company ${esc(company)} local update</strong><p class="sub">${c.training_rows} training rows</p></div></div>
        <dl class="kv rows">
          <div><dt>Local reconstruction error</dt><dd>${fix(c.local_train_reconstruction_error, 4)}</dd></div>
          <div><dt>Parameter change norm</dt><dd>${fix(c.local_parameter_change_norm)}</dd></div>
        </dl>
        ${layerList((c.largest_changed_layers || []).slice(0, 3))}
      </article>`).join('');
    const agg = r.server_aggregate || {};
    return `<article class="card round-card">
      <div class="round-top">
        <span class="round-index">R${r.round}</span>
        <div class="round-title"><h3>Round ${r.round}</h3><p class="sub">Server broadcast: ${r.broadcast_parameters?.parameter_count || 0} parameter tensors · norm ${fix(r.broadcast_parameters?.parameter_norm)}</p></div>
        <span class="badge idle">${r.participating_clients} clients</span>
      </div>
      <div class="flow">${stages.map((s, i) => `<span><b>${i + 1}</b>${esc(s)}</span>`).join('')}</div>
      <div class="client-grid">${clients}</div>
      <article class="sub-card aggregate">
        <div class="sub-card-head"><strong>FedAvg server aggregation</strong><span class="muted">${esc(agg.weighted_by || 'weighted average')}</span></div>
        <dl class="kv">
          <div><dt>Global parameter change</dt><dd>${fix(agg.global_parameter_change_norm)}</dd></div>
          <div><dt>Redistributed to</dt><dd>${esc((r.redistribution?.global_model_sent_to || []).map((c) => 'Company ' + c).join(', ') || '—')}</dd></div>
        </dl>
        ${layerList((agg.largest_changed_layers || []).slice(0, 5))}
      </article>
    </article>`;
  }).join('');

  $('#anomalyGrid').innerHTML = run.company_results.map((r) => {
    const s = r.score_summary || {};
    const rows = [
      ['Benign mean', s.benign_mean, 'green'],
      ['Benign p95', s.benign_p95, 'green'],
      ['Attack mean', s.attack_mean, 'orange'],
    ];
    const scaleMax = Math.max(...[s.benign_mean, s.benign_p95, s.attack_mean, r.threshold].filter(num), 1e-9);
    const pos = (v) => (num(v) && v > 0 ? Math.min(100, (Math.log10(1 + v) / Math.log10(1 + scaleMax)) * 100) : 0);
    const marker = num(r.threshold) ? `<span class="marker" style="left:${pos(r.threshold)}%"></span>` : '';
    return `<article class="card anomaly-card">
      <div class="card-head">
        <div class="head-id"><span class="avatar">${esc(r.company)}</span><div><h3>Company ${esc(r.company)}</h3><p class="sub">${r.attack_test_rows || 0} attacks in test split</p></div></div>
      </div>
      ${rows.map(([label, v, tone]) => `<div class="anomaly-row"><div class="stat-head"><span>${label}</span><b>${fix(v)}</b></div><div class="anomaly-track"><i class="fill ${tone}" style="width:${pos(v)}%"></i>${marker}</div></div>`).join('')}
      <div class="threshold-note"><span class="marker-key"></span>Threshold <b>${fix(r.threshold, 4)}</b><span class="muted">· ${esc(r.threshold_source)}</span></div>
    </article>`;
  }).join('');
  renderFlow();
}

/* ---------- FedAvg flow diagram ---------- */
function flowCardHtml() {
  return `<section class="card flow-card">
    <div class="card-head">
      <div><h3>FedAvg topology</h3><p class="sub">How each round moves parameters between company nodes and the server</p></div>
      <div class="segmented" id="flowRounds"></div>
    </div>
    <div class="flow-diagram" id="flowDiagram"></div>
  </section>`;
}

function renderFlow() {
  const root = $('#flowDiagram');
  if (!root || !activeRun) return;
  const rounds = activeRun.round_logs || [];
  if (!rounds.length) { root.innerHTML = '<div class="empty-card">No rounds recorded.</div>'; return; }
  if (flowRound == null || flowRound >= rounds.length) flowRound = rounds.length - 1;
  const r = rounds[flowRound];
  const isFinal = flowRound === rounds.length - 1;
  $('#flowRounds').innerHTML = rounds.map((x, i) => `<button class="${i === flowRound ? 'active' : ''}" data-round="${i}">R${x.round}</button>`).join('');
  $('#flowRounds').querySelectorAll('button').forEach((b) => b.addEventListener('click', () => { flowRound = +b.dataset.round; renderFlow(); }));

  const clients = Object.entries(r.clients || {});
  const sentTo = new Set(r.redistribution?.global_model_sent_to || []);
  const agg = r.server_aggregate || {};
  const resultFor = (c) => (activeRun.company_results || []).find((x) => x.company === c);

  const left = clients.map(([c, info]) => `
    <article class="fd-node" data-node="src-${esc(c)}">
      <div class="fd-head">
        <span class="fd-icon">${ICONS.node}</span>
        <strong>Company ${esc(c)}</strong>
        <span class="tag">Local</span>
      </div>
      <div class="fd-chips">
        <span>${info.training_rows} rows</span>
        <span>Update ${fix(info.local_parameter_change_norm)}</span>
        <span>Err ${fix(info.local_train_reconstruction_error)}</span>
      </div>
    </article>`).join('');

  const center = `
    <article class="fd-node fd-server" data-node="server">
      <div class="fd-head">
        <span class="fd-icon dark">${ICONS.server}</span>
        <div><strong>FedAvg server</strong><small>Round ${r.round} of ${rounds.length}</small></div>
      </div>
      <dl class="fd-kv">
        <div><dt>Global change</dt><dd>${fix(agg.global_parameter_change_norm)}</dd></div>
        <div><dt>Clients</dt><dd>${r.participating_clients}</dd></div>
        <div><dt>Tensors</dt><dd>${r.broadcast_parameters?.parameter_count ?? '—'}</dd></div>
        <div><dt>Mean train error</dt><dd>${fix(r.mean_train_reconstruction_error)}</dd></div>
      </dl>
      <p class="fd-foot">Weighted by ${esc(agg.weighted_by || 'training rows')}</p>
    </article>`;

  const right = clients.map(([c]) => {
    const res = resultFor(c);
    const m = res?.metrics || {};
    const received = sentTo.has(c);
    const chips = isFinal && res
      ? `<span>F1 ${pct(m.f1)}</span><span>FPR ${pct(m.false_positive_rate)}</span><span>Thr ${fix(res.threshold)}</span>`
      : `<span>${received ? 'Global model received' : 'Not redistributed'}</span><span>Next: round ${r.round + 1}</span>`;
    return `
    <article class="fd-node" data-node="dst-${esc(c)}">
      <div class="fd-head">
        <span class="fd-icon">${ICONS.model}</span>
        <strong>Company ${esc(c)}</strong>
        <span class="tag ${received ? 'ok' : 'warn'}">${received ? 'Received' : 'Pending'}</span>
      </div>
      <div class="fd-chips">${chips}</div>
    </article>`;
  }).join('');

  root.innerHTML = `
    <svg class="flow-lines" aria-hidden="true"></svg>
    <div class="flow-labels"></div>
    <div class="fd-col"><div class="fd-col-title">Local training</div><div class="fd-stack">${left}</div></div>
    <div class="fd-col fd-mid"><div class="fd-col-title">Weighted average</div><div class="fd-stack">${center}</div></div>
    <div class="fd-col"><div class="fd-col-title">${isFinal ? 'Global model · test result' : 'Redistribution'}</div><div class="fd-stack">${right}</div></div>`;
  root._edges = [
    ...clients.map(([c], i) => ({ from: `src-${c}`, to: 'server', tone: 'accent', label: i === Math.floor(clients.length / 2) ? 'Update' : '' })),
    ...clients.map(([c], i) => ({ from: 'server', to: `dst-${c}`, tone: sentTo.has(c) ? 'accent' : 'muted', label: i === Math.floor(clients.length / 2) ? 'Broadcast' : '' })),
  ];
  requestAnimationFrame(() => drawConnectors(root, root._edges));
}

function redrawFlow() {
  const root = $('#flowDiagram');
  if (root && root._edges) drawConnectors(root, root._edges);
}

function layerList(layers) {
  if (!layers.length) return '';
  return `<div class="layers">${layers.map((x) => `<div class="layer-row"><span class="mono">${esc(x.parameter)}</span><b>${fix(x.change_norm)}</b></div>`).join('')}</div>`;
}

function setTrainLoading(on) {
  $('#trainLabel').textContent = on ? 'Training FedAvg rounds…' : 'Start FedAvg training';
  $('#trainIcon').innerHTML = on ? '<span class="spinner"></span>' : ICONS.arrow;
}

$('#trainBtn').addEventListener('click', async () => {
  const problem = [['#seed', 'Seed'], ['#rounds', 'Rounds'], ['#localEpochs', 'Local epochs'], ['#hidden', 'Hidden size']]
    .map(([sel, label]) => { const el = $(sel); const msg = checkInput(el, label); el.classList.toggle('invalid', !!msg); return msg; })
    .find(Boolean);
  if (problem) { toast(problem, 'error'); return; }
  training = true;
  $('#trainBtn').disabled = true;
  setTrainLoading(true);
  toast('Starting FedAvg rounds…');
  const body = {
    seed: +$('#seed').value,
    rounds: +$('#rounds').value,
    local_epochs: +$('#localEpochs').value,
    hidden_dim: +$('#hidden').value,
    latent_dim: 16,
    learning_rate: 0.001,
  };
  try {
    const r = await fetch('/api/train', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const d = await r.json();
    if (!r.ok) throw new Error(errorText(d, 'Training failed'));
    toast('Training complete');
  } catch (e) {
    toast(e.message, 'error');
  } finally {
    training = false;
    setTrainLoading(false);
    lastStatusJson = '';
    await refresh();
    $('#trainBtn').disabled = readyCount < 2;
  }
});

$('#resetBtn').addEventListener('click', async () => {
  try {
    await fetch('/api/reset', { method: 'POST' });
    for (const company of COMPANIES) $(`#file-${company}`).value = '';
    $('#runTitle').textContent = 'Waiting for company uploads';
    $('#runBadge').textContent = 'Not trained';
    $('#runBadge').className = 'badge idle';
    toast('Demo reset');
  } catch (e) {
    toast('Reset failed: server unavailable', 'error');
  }
  lastStatusJson = '';
  refresh();
});

function showTab(name) {
  document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t.dataset.tab === name));
  document.querySelectorAll('.tab-view').forEach((v) => v.classList.toggle('active', v.id === name));
  if (name === 'history') renderHistory();
  if (name === 'rounds') requestAnimationFrame(redrawFlow);
  if (location.hash !== '#/' + name) history.replaceState(null, '', '#/' + name);
}
document.querySelectorAll('.tab').forEach((tab) => tab.addEventListener('click', () => showTab(tab.dataset.tab)));
document.querySelectorAll('[data-goto]').forEach((el) => el.addEventListener('click', () => showTab(el.dataset.goto)));

let toastTimer;
function toast(text, type = 'info') {
  const el = $('#toast');
  el.textContent = text;
  el.className = `toast show ${type}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 3200);
}

function renderCompanyDashboards(companies, run) {
  const entries = Object.entries(companies || {});
  if (!entries.length) {
    $('#companyDashboards').innerHTML = '<div class="empty-card">Upload a company to create a local dashboard.</div>';
    return;
  }
  const latestRound = run?.round_logs?.length ? run.round_logs[run.round_logs.length - 1] : null;
  $('#companyDashboards').innerHTML = entries.map(([company, item]) => {
    const result = (run?.company_results || []).find((r) => r.company === company);
    const metrics = result?.metrics || {};
    const client = latestRound?.clients?.[company];
    const largest = (client?.largest_changed_layers || []).slice(0, 3);
    return `<article class="card metric-card">
      <div class="card-head">
        <div class="head-id"><span class="avatar">${company}</span><div><h3>Company ${company}</h3><p class="sub file-name">Local node · ${esc(item.filename)}</p></div></div>
        <a class="icon-link" href="/company/${company}" target="_blank" rel="noopener" title="Open Company ${company} page">${ICONS.external}</a>
      </div>
      ${splitBar(item.benign, item.attack)}
      <div class="dist-meta">
        <span><i class="lg-benign"></i>${item.benign} benign</span>
        <span><i class="lg-attack"></i>${item.attack} attack</span>
        <span class="muted">${item.rows} rows</span>
      </div>
      <div class="big">${result ? pct(metrics.f1) : '—'}</div>
      <div class="big-label">${result ? 'Local test F1' : 'Waiting for FedAvg run'}</div>
      ${result ? `<div class="chip-row"><span class="chip">FPR <b>${pct(metrics.false_positive_rate)}</b></span><span class="chip">FNR <b>${pct(metrics.false_negative_rate)}</b></span></div>` : ''}
      <dl class="kv rows">
        <div><dt>Local training rows</dt><dd>${client?.training_rows ?? 'waiting'}</dd></div>
        <div><dt>Local parameter update</dt><dd>${client ? fix(client.local_parameter_change_norm) : 'waiting'}</dd></div>
      </dl>
      ${layerList(largest)}
    </article>`;
  }).join('');
}

function drawHistoryCharts() {
  const runs = historyRuns;
  drawLineChart(
    $('#historyParamChart'),
    [{ name: 'Total global change', color: COLORS.green, values: runs.map((run) => (run.round_logs || []).reduce((s, r) => s + (r.server_aggregate?.global_parameter_change_norm || 0), 0)) }],
    runs.map((run) => run.run_id),
  );
  const latest = runs.length ? runs[runs.length - 1] : null;
  const latestRounds = latest?.round_logs || [];
  drawLineChart(
    $('#historyLossChart'),
    [{ name: 'Mean train error', color: COLORS.orange, values: latestRounds.map((r) => r.mean_train_reconstruction_error) }],
    latestRounds.map((r) => `R${r.round}`),
  );
}

async function renderHistory() {
  try {
    const response = await fetch('/api/history');
    const data = await response.json();
    historyRuns = data.runs || [];
    drawHistoryCharts();
    $('#historyTable').innerHTML = historyRuns.slice().reverse().map((run) => {
      const verified = run.schema_version === 2;
      const provenance = verified
        ? Object.entries(run.data_provenance || {}).map(([c, p]) => `<span>${esc(c)}: ${esc(p.filename)} · <span class="mono">SHA256 ${esc(short(p.sha256))}</span></span>`).join('')
        : '<span>This archived record predates input hashes and cannot be linked conclusively to an uploaded CSV.</span>';
      return `<article class="history-row">
        <div class="history-id"><span class="mono">${esc(run.run_id)}</span><small>${esc(run.timestamp)}</small></div>
        <div class="history-body">
          <div class="history-meta">Seed ${esc(run.seed)} · ${esc((run.companies || []).join(', '))} · ${esc(run.rounds)} rounds · ${esc(run.local_epochs)} local epoch(s)</div>
          <div class="history-prov">${provenance}</div>
        </div>
        <span class="badge ${verified ? 'live' : 'idle'}">${verified ? 'Provenance verified' : 'Legacy run'}</span>
      </article>`;
    }).join('') || '<div class="empty-card">No completed runs yet.</div>';
  } catch (error) {
    $('#historyTable').innerHTML = `<div class="empty-card">${esc(error.message)}</div>`;
  }
}

function renderNoActiveRun() {
  activeRun = null;
  $('#runTitle').textContent = 'Waiting for uploads and a new training run';
  $('#runBadge').textContent = 'No active run';
  $('#runBadge').className = 'badge idle';
  $('#metricsGrid').innerHTML = '<div class="empty-card">Archived runs are in Run history. Upload this session\'s company CSVs and start training to create a provenance-linked result.</div>';
  $('#roundLog').innerHTML = '<div class="empty-card">No active FedAvg rounds.</div>';
  $('#anomalyGrid').innerHTML = '<div class="empty-card">No active-run anomaly scores.</div>';
}

let resizeTimer;
window.addEventListener('resize', () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { drawHistoryCharts(); redrawFlow(); }, 150);
});

const initialTab = location.hash.replace(/^#\/?/, '');
if (initialTab && document.getElementById(initialTab)?.classList.contains('tab-view')) showTab(initialTab);

refresh();
// Pick up uploads made from the company node pages without a manual reload.
setInterval(() => { if (!training) refresh(false); }, 4000);
