const company = (location.pathname.split('/').filter(Boolean).pop() || 'A').toUpperCase();
const $ = (s) => document.querySelector(s);
const { esc, num, pct, fix, short, errorText, statBar, splitBar, drawLineChart, COLORS } = window.UI;

document.title = `Company ${company} Local Node`;
$('#companyName').textContent = `Company ${company}`;

let lastJson = '';
let lastData = null;

$('#companyFile').addEventListener('change', async () => {
  const input = $('#companyFile');
  const file = input.files[0];
  if (!file) return;
  const form = new FormData();
  form.append('file', file);
  $('#companyFileLabel').textContent = 'Uploading…';
  try {
    // No sample_cap parameter: the server applies the cap set on the server dashboard.
    const response = await fetch(`/api/upload/${company}`, { method: 'POST', body: form });
    const result = await response.json();
    if (!response.ok) throw new Error(errorText(result, 'Upload failed'));
    lastJson = '';
    await refresh();
  } catch (error) {
    $('#companyMeta').textContent = error.message;
    $('#companyMeta').classList.add('error-text');
    $('#companyFileLabel').textContent = 'Choose CSV file';
  } finally {
    input.value = '';
  }
});

function drawCharts(data) {
  if (!data) return;
  const rounds = data.rounds || [];
  const multiRun = new Set(rounds.map((r) => r.run_id)).size > 1;
  drawLineChart(
    $('#companyParameterChart'),
    [
      { name: 'Local update norm', color: COLORS.green, values: rounds.map((r) => r.local?.local_parameter_change_norm || 0) },
      { name: 'Server global change', color: COLORS.orange, values: rounds.map((r) => r.server_global_change || 0) },
    ],
    rounds.map((r) => (multiRun ? `${String(r.run_id).slice(0, 4)} R${r.round}` : `R${r.round}`)),
  );
  const history = data.run_history || [];
  drawLineChart(
    $('#companyMetricChart'),
    [
      { name: 'F1 score', color: COLORS.green, values: history.map((h) => (h.result?.metrics?.f1 || 0) * 100), format: (v) => v.toFixed(1) + '%' },
      { name: 'False positive rate', color: COLORS.orange, values: history.map((h) => (h.result?.metrics?.false_positive_rate || 0) * 100), format: (v) => v.toFixed(1) + '%' },
    ],
    history.map((h) => h.run_id),
  );
}

function render(data) {
  const status = $('#companyStatus');
  const meta = $('#companyMeta');
  meta.classList.remove('error-text');
  if (num(data.sample_cap)) $('#companyCap').textContent = `Sample cap ${data.sample_cap} rows · set on dashboard`;
  if (data.data.uploaded) {
    status.textContent = 'Data ready';
    status.className = 'badge live';
    $('#companyFileLabel').textContent = 'Replace CSV file';
    meta.innerHTML =
      `<span class="file-name">${esc(data.data.filename)}</span>` +
      `<span>${data.data.sampled_rows}/${data.data.source_rows} rows · ${data.data.features} features</span>` +
      `<span class="mono">SHA256 ${esc(short(data.data.source_sha256))}</span>`;
    const total = data.data.rows || 0;
    const benign = data.data.benign || 0;
    const attack = data.data.attack || 0;
    $('#distribution').innerHTML =
      splitBar(benign, attack) +
      `<div class="dist-meta"><span><i class="lg-benign"></i>Benign <b>${benign}</b> <em>${total ? pct(benign / total, 0) : ''}</em></span><span><i class="lg-attack"></i>Attack <b>${attack}</b> <em>${total ? pct(attack / total, 0) : ''}</em></span></div>`;
  } else {
    status.textContent = 'Not uploaded';
    status.className = 'badge idle';
    $('#companyFileLabel').textContent = 'Choose CSV file';
    meta.textContent = "Choose this company's CSV.";
    $('#distribution').innerHTML = '';
  }

  const resultSub = $('#companyResultSub');
  const resultBadge = $('#companyResultBadge');
  if (data.result_source === 'active') {
    resultSub.textContent = `Active run ${data.result_run_id}`;
    resultBadge.textContent = 'Active';
    resultBadge.className = 'badge live';
  } else if (data.result_source === 'archived') {
    resultSub.textContent = `Archived run ${data.result_run_id} · not from the current uploads`;
    resultBadge.textContent = 'Archived';
    resultBadge.className = 'badge idle';
  } else {
    resultSub.textContent = 'No run yet';
    resultBadge.textContent = 'Waiting';
    resultBadge.className = 'badge idle';
  }

  if (data.result) {
    const m = data.result.metrics || {};
    $('#companyMetrics').innerHTML =
      `<div class="big">${pct(m.f1)}</div><div class="big-label">Local test F1</div>` +
      statBar('Precision', m.precision) +
      statBar('Recall', m.recall) +
      statBar('False positive rate', m.false_positive_rate, 'orange') +
      statBar('False negative rate', m.false_negative_rate, 'orange') +
      `<div class="threshold-note">Threshold <b>${fix(data.result.threshold, 4)}</b><span class="muted">· ${esc(data.result.threshold_source)}</span></div>`;
  } else {
    $('#companyMetrics').innerHTML = '<div class="empty-card">Waiting for FedAvg run</div>';
  }

  $('#companyRunHistory').innerHTML = (data.run_history || []).slice().reverse().map((run) => {
    const m = run.result?.metrics || {};
    const latestRound = run.rounds?.[run.rounds.length - 1]?.local || {};
    return `<article class="history-row">
      <div class="history-id"><span class="mono">${esc(run.run_id)}</span><small>${esc(run.timestamp)}</small></div>
      <div class="history-body">
        <div class="history-meta">Seed ${esc(run.seed)} · F1 ${pct(m.f1)} · FPR ${pct(m.false_positive_rate)} · Final local update ${fix(latestRound.local_parameter_change_norm, 4)}</div>
        <div class="history-prov"><span>${esc(latestRound.explanation || 'No local explanation recorded.')}</span></div>
      </div>
      <span class="badge ${run.result ? 'live' : 'idle'}">${run.result ? 'Participated' : 'Not in run'}</span>
    </article>`;
  }).join('') || '<div class="empty-card">No completed runs yet.</div>';

  if (data.rounds?.length) {
    $('#roundJourney').innerHTML = data.rounds.slice().reverse().map((r) => {
      const local = r.local || {};
      const layers = (local.largest_changed_layers || []).slice(0, 5)
        .map((x) => `<div class="layer-row"><span class="mono">${esc(x.parameter)}</span><b>${fix(x.change_norm, 4)}</b></div>`).join('');
      const steps = ['Server base', 'Local train', 'Upload update', 'FedAvg', 'Received global'];
      return `<article class="sub-card journey">
        <div class="sub-card-head">
          <strong>${r.run_id ? `<span class="mono">${esc(r.run_id)}</span> · ` : ''}Round ${r.round}</strong>
          <span class="badge ${r.redistributed ? 'live' : 'idle'}">${r.redistributed ? 'Global model received' : 'Waiting for redistribution'}</span>
        </div>
        <div class="flow">${steps.map((s, i) => `<span><b>${i + 1}</b>${s}</span>`).join('')}</div>
        <dl class="kv four">
          <div><dt>Training rows</dt><dd>${local.training_rows || '—'}</dd></div>
          <div><dt>Update norm</dt><dd>${fix(local.local_parameter_change_norm || 0, 4)}</dd></div>
          <div><dt>Mean absolute change</dt><dd>${fix(local.mean_absolute_parameter_change || 0, 6)}</dd></div>
          <div><dt>Maximum absolute change</dt><dd>${fix(local.maximum_absolute_parameter_change || 0, 6)}</dd></div>
        </dl>
        <div class="explain"><b>Why parameters changed</b><p>${esc(local.explanation || 'The observed update is the difference between the base model and this Company local model. No causal traffic diagnosis is implied.')}</p></div>
        <div class="layers-title">Changed parameters</div>
        ${layers ? `<div class="layers">${layers}</div>` : '<div class="empty-card">No parameter changes reported</div>'}
      </article>`;
    }).join('');
  } else {
    $('#roundJourney').innerHTML = '<div class="empty-card">Waiting for server broadcast</div>';
  }

  drawCharts(data);
}

async function refresh() {
  try {
    const response = await fetch(`/api/company/${company}/status`);
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Unknown company');
    const json = JSON.stringify(data);
    if (json === lastJson) return;
    lastJson = json;
    lastData = data;
    render(data);
  } catch (error) {
    $('#companyMeta').textContent = error.message;
    $('#companyMeta').classList.add('error-text');
  }
}

let resizeTimer;
window.addEventListener('resize', () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => drawCharts(lastData), 150);
});

refresh();
setInterval(refresh, 2000);
