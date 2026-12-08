/* Shared helpers for the server dashboard and company node pages. */
(function () {
  const COLORS = {
    green: '#6ea72e',
    orange: '#e5833a',
    ink: '#141813',
    grid: '#eceee9',
    axis: '#a1a69d',
    connector: '#d4d8d0',
  };
  const SANS = '"Plus Jakarta Sans", Inter, system-ui, sans-serif';
  const MONO = '"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace';

  const num = (v) => typeof v === 'number' && Number.isFinite(v);
  const reduceMotion = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const easeOut = (t) => 1 - Math.pow(1 - t, 3);
  const DRAW_MS = 900;
  const PULSE_MS = 2200;
  const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const pct = (v, d = 1) => (num(v) ? (v * 100).toFixed(d) + '%' : '—');
  const fix = (v, d = 3) => (num(v) ? v.toFixed(d) : '—');
  const clamp01 = (v) => (num(v) ? Math.max(0, Math.min(1, v)) : 0);
  const short = (hash, n = 12) => (hash ? String(hash).slice(0, n) + '…' : '—');

  /* Turns a FastAPI error body (string detail or validation list) into readable text. */
  function errorText(body, fallback) {
    const d = body && body.detail;
    if (!d) return fallback;
    if (typeof d === 'string') return d;
    if (Array.isArray(d)) {
      return d.map((e) => {
        const field = Array.isArray(e.loc) ? e.loc[e.loc.length - 1] : '';
        return field ? `${String(field).replace(/_/g, ' ')}: ${e.msg}` : e.msg;
      }).join(' · ');
    }
    return fallback;
  }

  const ICONS = {
    external: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M14 4h6v6"/><path d="M20 4l-9 9"/><path d="M19 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1h5"/></svg>',
    upload: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 15V4"/><path d="M7 9l5-5 5 5"/><path d="M4 15v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4"/></svg>',
    arrow: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h14"/><path d="M13 6l6 6-6 6"/></svg>',
    server: '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="4" y="4" width="16" height="7" rx="2"/><rect x="4" y="13" width="16" height="7" rx="2"/><path d="M8 7.5h.01M8 16.5h.01"/></svg>',
    node: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 20V6a1 1 0 0 1 1-1h8a1 1 0 0 1 1 1v14"/><path d="M14 10h5a1 1 0 0 1 1 1v9"/><path d="M3 20h18"/></svg>',
    model: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5"/></svg>',
  };

  function hexA(hex, a) {
    const n = parseInt(hex.slice(1), 16);
    return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
  }

  function niceTicks(min, max, count) {
    const raw = (max - min) / count;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const norm = raw / mag;
    const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
    const lo = Math.floor(min / step) * step;
    const hi = Math.ceil(max / step) * step;
    const out = [];
    for (let v = lo; v <= hi + step / 2; v += step) out.push(+v.toFixed(10));
    return out;
  }

  function fmtTick(v) {
    const a = Math.abs(v);
    if (a >= 1000) return (v / 1000).toFixed(a >= 10000 ? 0 : 1) + 'k';
    if (a >= 10) return v.toFixed(0);
    if (a >= 1) return v.toFixed(1);
    if (a === 0) return '0';
    return v.toPrecision(2);
  }

  function fmtValue(v) {
    if (!num(v)) return '—';
    const a = Math.abs(v);
    return a >= 100 ? v.toFixed(1) : a >= 1 ? v.toFixed(2) : v.toFixed(3);
  }

  function setFont(ctx, weight, size, family, spacing) {
    ctx.font = `${weight} ${size}px ${family}`;
    if ('letterSpacing' in ctx) ctx.letterSpacing = spacing || '0px';
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  /* Monotone cubic interpolation: smooth curves that never overshoot the data. */
  function tracePath(ctx, pts, move = true) {
    const n = pts.length;
    if (move) ctx.moveTo(pts[0][0], pts[0][1]);
    if (n === 1) return;
    const dx = [], m = [];
    for (let i = 0; i < n - 1; i++) {
      dx[i] = pts[i + 1][0] - pts[i][0];
      m[i] = (pts[i + 1][1] - pts[i][1]) / (dx[i] || 1);
    }
    const t = [m[0]];
    for (let i = 1; i < n - 1; i++) t[i] = m[i - 1] * m[i] <= 0 ? 0 : (m[i - 1] + m[i]) / 2;
    t[n - 1] = m[n - 2];
    for (let i = 0; i < n - 1; i++) {
      if (m[i] === 0) { t[i] = 0; t[i + 1] = 0; continue; }
      const a = t[i] / m[i], b = t[i + 1] / m[i], s = a * a + b * b;
      if (s > 9) { const k = 3 / Math.sqrt(s); t[i] = k * a * m[i]; t[i + 1] = k * b * m[i]; }
    }
    for (let i = 0; i < n - 1; i++) {
      const h = dx[i] / 3;
      ctx.bezierCurveTo(pts[i][0] + h, pts[i][1] + h * t[i], pts[i + 1][0] - h, pts[i + 1][1] - h * t[i + 1], pts[i + 1][0], pts[i + 1][1]);
    }
  }

  /* Small mono pill with a coloured dot, the label style used across charts and diagrams. */
  function drawPill(ctx, text, x, y, color) {
    setFont(ctx, 600, 10, MONO, '0.6px');
    const tw = ctx.measureText(text).width;
    const w = tw + 26, h = 20;
    roundRect(ctx, x, y, w, h, 10);
    ctx.fillStyle = '#fff';
    ctx.fill();
    ctx.fillStyle = hexA(color, 0.07);
    ctx.fill();
    ctx.strokeStyle = hexA(color, 0.35);
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x + 10, y + h / 2, 2.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, x + 17, y + h / 2 + 0.5);
    return w;
  }

  function render(canvas, hover, now = performance.now()) {
    const st = canvas._chart;
    const progress = st.start == null ? 1 : easeOut(Math.min(1, (now - st.start) / DRAW_MS));
    st.progress = progress;
    const { series, labels } = st;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (!w || !h) return false;
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const left = 44, right = 18, top = 30, bottom = 30;
    const pw = w - left - right;
    const ph = h - top - bottom;

    // Faint square grid behind the plot, as in a blueprint.
    ctx.strokeStyle = 'rgba(20,24,19,0.035)';
    ctx.lineWidth = 1;
    const cell = 22;
    ctx.beginPath();
    for (let x = left; x <= w - right + 0.5; x += cell) { ctx.moveTo(Math.round(x) + 0.5, top); ctx.lineTo(Math.round(x) + 0.5, top + ph); }
    for (let y = top + ph; y >= top - 0.5; y -= cell) { ctx.moveTo(left, Math.round(y) + 0.5); ctx.lineTo(w - right, Math.round(y) + 0.5); }
    ctx.stroke();

    const values = series.flatMap((s) => s.values).filter(num);
    if (!values.length) {
      ctx.fillStyle = COLORS.axis;
      setFont(ctx, 600, 10.5, MONO, '1px');
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('NO DATA YET', w / 2, top + ph / 2);
      st.geom = null;
      return true;
    }

    let min = Math.min(0, ...values);
    let max = Math.max(...values);
    if (max === min) max = min + 1;
    const ticks = niceTicks(min, max, 4);
    min = ticks[0];
    max = ticks[ticks.length - 1];
    const n = Math.max(1, labels.length, ...series.map((s) => s.values.length));
    const xAt = (i) => (n === 1 ? left + pw / 2 : left + (i * pw) / (n - 1));
    const yAt = (v) => top + ph - ((v - min) / (max - min)) * ph;
    st.geom = { left, right, top, ph, pw, n, xAt, yAt, w, h };

    // Value axis.
    setFont(ctx, 500, 10, MONO);
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ticks.forEach((t) => {
      const y = Math.round(yAt(t)) + 0.5;
      ctx.strokeStyle = t === min ? '#dfe2db' : COLORS.grid;
      ctx.setLineDash(t === min ? [] : [2, 4]);
      ctx.beginPath();
      ctx.moveTo(left, y);
      ctx.lineTo(w - right, y);
      ctx.stroke();
      ctx.fillStyle = COLORS.axis;
      ctx.fillText(fmtTick(t), left - 10, y);
    });
    ctx.setLineDash([]);

    // Category axis.
    ctx.textBaseline = 'top';
    const maxLabels = Math.max(1, Math.floor(pw / 78));
    const step = Math.ceil(labels.length / maxLabels);
    labels.forEach((label, i) => {
      if (i % step !== 0) return;
      const text = String(label);
      const x = xAt(i);
      const tw = ctx.measureText(text).width;
      ctx.textAlign = x - tw / 2 < 2 ? 'left' : x + tw / 2 > w - 2 ? 'right' : 'center';
      const tx = ctx.textAlign === 'left' ? Math.max(2, x - 6) : ctx.textAlign === 'right' ? Math.min(w - 2, x + 6) : x;
      ctx.fillStyle = hover === i ? COLORS.ink : COLORS.axis;
      ctx.fillText(text, tx, h - bottom + 11);
    });

    // Hover guide.
    if (hover != null) {
      const x = Math.round(xAt(hover)) + 0.5;
      ctx.strokeStyle = '#c9cdc5';
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(x, top);
      ctx.lineTo(x, top + ph);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Series lines, revealed left to right while the chart animates in.
    const revealX = left + (n === 1 ? pw : pw * progress) + 1;
    const pulse = progress >= 1 && !reduceMotion() ? ((now - (st.start || 0)) % PULSE_MS) / PULSE_MS : null;
    const ends = [];
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, revealX, h);
    ctx.clip();
    series.forEach((s) => {
      const pts = s.values.map((v, i) => (num(v) ? [xAt(i), yAt(v), i, v] : null)).filter(Boolean);
      if (!pts.length) return;
      if (pts.length > 1) {
        const g = ctx.createLinearGradient(0, top, 0, top + ph);
        g.addColorStop(0, hexA(s.color, 0.09));
        g.addColorStop(1, hexA(s.color, 0));
        ctx.fillStyle = g;
        ctx.beginPath();
        tracePath(ctx, pts);
        ctx.lineTo(pts[pts.length - 1][0], yAt(min));
        ctx.lineTo(pts[0][0], yAt(min));
        ctx.closePath();
        ctx.fill();
      }
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 1.6;
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.beginPath();
      tracePath(ctx, pts);
      ctx.stroke();
      pts.forEach((p, idx) => {
        if (p[0] > revealX + 0.5) return;
        const last = idx === pts.length - 1;
        const active = hover === p[2];
        if (last && pulse != null && hover == null) {
          ctx.strokeStyle = hexA(s.color, 0.45 * (1 - pulse));
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(p[0], p[1], 4 + pulse * 11, 0, Math.PI * 2);
          ctx.stroke();
        }
        if (last || active) {
          ctx.fillStyle = hexA(s.color, 0.16);
          ctx.beginPath();
          ctx.arc(p[0], p[1], 7, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.fillStyle = last || active ? s.color : '#fff';
        ctx.beginPath();
        ctx.arc(p[0], p[1], last || active ? 3.5 : 2.75, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = s.color;
        ctx.lineWidth = 1.5;
        ctx.stroke();
      });
      const lp = pts[pts.length - 1];
      ends.push({ x: lp[0], y: lp[1], color: s.color, text: (s.format || fmtValue)(lp[3]).toUpperCase() });
    });

    ctx.restore();

    // Latest-value pills, kept apart so they never overlap (shown once the line has drawn in).
    if (hover == null && progress >= 1) {
      ends.sort((a, b) => a.y - b.y);
      let lastBottom = -Infinity;
      ends.forEach((e) => {
        setFont(ctx, 600, 10, MONO, '0.6px');
        const pw2 = ctx.measureText(e.text).width + 26;
        let px = e.x - pw2 - 12;
        if (px < left + 4) px = e.x + 12;
        let py = Math.max(e.y - 26, top - 24, lastBottom + 4);
        lastBottom = py + 20;
        drawPill(ctx, e.text, px, py, e.color);
      });
    } else if (hover != null) {
      drawTooltip(ctx, st, hover);
    }
    return true;
  }

  /* One shared animation loop for every visible chart (draw-in, then a slow endpoint pulse). */
  const liveCharts = new Set();
  let ticking = false;
  let lastIdle = 0;
  function tick(now) {
    let animating = false;
    let visible = 0;
    liveCharts.forEach((canvas) => {
      if (!canvas.isConnected) { liveCharts.delete(canvas); return; }
      if (!canvas.clientWidth) return;
      visible++;
      const drawing = canvas._chart.start != null && now - canvas._chart.start < DRAW_MS;
      animating = animating || drawing;
    });
    // Full frame rate while lines draw in; about 30 fps for the gentle pulse afterwards.
    if (animating || now - lastIdle > 33) {
      lastIdle = now;
      liveCharts.forEach((canvas) => { if (canvas.isConnected && canvas.clientWidth) render(canvas, canvas._hover ?? null, now); });
    }
    if (liveCharts.size && (visible || animating)) requestAnimationFrame(tick);
    else ticking = false;
  }
  function startTicker() {
    if (ticking || reduceMotion()) return;
    ticking = true;
    requestAnimationFrame(tick);
  }

  function drawTooltip(ctx, st, i) {
    const g = st.geom;
    const rows = st.series.map((s) => ({ name: s.name || '', color: s.color, value: (s.format || fmtValue)(s.values[i]) }));
    const title = String(st.labels[i] ?? '').toUpperCase();
    setFont(ctx, 500, 12, SANS);
    const nameW = Math.max(...rows.map((r) => ctx.measureText(r.name).width), 0);
    setFont(ctx, 600, 12, SANS);
    const valW = Math.max(...rows.map((r) => ctx.measureText(r.value).width), 0);
    setFont(ctx, 600, 10, MONO, '0.6px');
    const titleW = ctx.measureText(title).width;
    const w = Math.max(titleW, 14 + nameW + 18 + valW) + 24;
    const h = 34 + rows.length * 19;
    let x = g.xAt(i) + 14;
    if (x + w > g.w - 4) x = g.xAt(i) - w - 14;
    const y = g.top;
    ctx.save();
    ctx.shadowColor = 'rgba(20,24,19,0.10)';
    ctx.shadowBlur = 18;
    ctx.shadowOffsetY = 6;
    roundRect(ctx, x, y, w, h, 10);
    ctx.fillStyle = '#fff';
    ctx.fill();
    ctx.restore();
    roundRect(ctx, x, y, w, h, 10);
    ctx.strokeStyle = '#e6e8e3';
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = COLORS.axis;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(title, x + 12, y + 16);
    rows.forEach((r, k) => {
      const ry = y + 36 + k * 19;
      ctx.fillStyle = r.color;
      ctx.beginPath();
      ctx.arc(x + 15, ry, 3, 0, Math.PI * 2);
      ctx.fill();
      setFont(ctx, 500, 12, SANS);
      ctx.fillStyle = '#6b7268';
      ctx.textAlign = 'left';
      ctx.fillText(r.name, x + 26, ry);
      setFont(ctx, 600, 12, SANS);
      ctx.fillStyle = COLORS.ink;
      ctx.textAlign = 'right';
      ctx.fillText(r.value, x + w - 12, ry);
    });
  }

  /**
   * Line chart sized to the canvas's CSS box (HiDPI aware) with hover tooltips.
   * series: [{ name, color, values: number[], format?: (v) => string }], labels: string[]
   * Returns false when the canvas is hidden and could not be drawn.
   */
  function drawLineChart(canvas, series, labels) {
    if (!canvas) return false;
    const sig = JSON.stringify([labels, series.map((s) => s.values)]);
    const changed = sig !== canvas._sig;
    const prevStart = canvas._chart ? canvas._chart.start : null;
    canvas._sig = sig;
    canvas._chart = { series, labels, geom: null, start: reduceMotion() ? null : (changed ? null : prevStart) };
    if (changed && !reduceMotion()) canvas._pendingDraw = true;
    if (!canvas._bound) {
      canvas._bound = true;
      canvas.addEventListener('mousemove', (ev) => {
        const g = canvas._chart && canvas._chart.geom;
        if (!g) return;
        const rect = canvas.getBoundingClientRect();
        const x = ev.clientX - rect.left;
        const i = g.n === 1 ? 0 : Math.round(((x - g.left) / g.pw) * (g.n - 1));
        const idx = Math.max(0, Math.min(g.n - 1, i));
        if (idx !== canvas._hover) { canvas._hover = idx; render(canvas, idx); }
      });
      canvas.addEventListener('mouseleave', () => { canvas._hover = null; render(canvas, null); });
    }
    canvas._hover = null;
    // Start the draw-in only when the chart is actually visible, so hidden tabs animate on first view.
    if (canvas._pendingDraw && canvas.clientWidth) {
      canvas._pendingDraw = false;
      canvas._chart.start = performance.now();
    }
    if (!reduceMotion()) { liveCharts.add(canvas); startTicker(); }
    return render(canvas, null);
  }

  /**
   * Draws curved connectors between nodes inside a .flow-diagram container.
   * edges: [{ from, to, tone: 'accent' | 'muted', label? }] where from/to are data-node ids.
   * Anchors on a shared node are spread vertically so lines fan in and out cleanly.
   */
  function drawConnectors(container, edges) {
    if (!container) return;
    const svg = container.querySelector('svg.flow-lines');
    const labelLayer = container.querySelector('.flow-labels');
    if (!svg || !container.clientWidth) return;
    const box = container.getBoundingClientRect();
    svg.setAttribute('width', box.width);
    svg.setAttribute('height', box.height);
    svg.setAttribute('viewBox', `0 0 ${box.width} ${box.height}`);
    if (getComputedStyle(svg).display === 'none') { svg.innerHTML = ''; labelLayer.innerHTML = ''; return; }

    const rectOf = (id) => {
      const el = container.querySelector(`[data-node="${id}"]`);
      if (!el) return null;
      const r = el.getBoundingClientRect();
      return { x: r.left - box.left, y: r.top - box.top, w: r.width, h: r.height };
    };
    const outCount = {}, inCount = {}, outSeen = {}, inSeen = {};
    edges.forEach((e) => { outCount[e.from] = (outCount[e.from] || 0) + 1; inCount[e.to] = (inCount[e.to] || 0) + 1; });
    const spread = (r, k, total) => (total <= 1 ? r.y + r.h / 2 : r.y + r.h * (0.3 + (0.4 * k) / (total - 1)));

    let paths = '';
    let edgeIndex = 0;
    const labels = [];
    edges.forEach((e) => {
      const a = rectOf(e.from), b = rectOf(e.to);
      if (!a || !b) return;
      const ko = (outSeen[e.from] = (outSeen[e.from] ?? -1) + 1);
      const ki = (inSeen[e.to] = (inSeen[e.to] ?? -1) + 1);
      const x1 = a.x + a.w, y1 = spread(a, ko, outCount[e.from]);
      const x2 = b.x, y2 = spread(b, ki, inCount[e.to]);
      const dx = Math.max(40, (x2 - x1) * 0.5);
      const d = `M${x1},${y1} C${x1 + dx},${y1} ${x2 - dx},${y2} ${x2},${y2}`;
      const accent = e.tone !== 'muted';
      const color = accent ? COLORS.green : COLORS.connector;
      paths += accent
        ? `<path class="flow-base" pathLength="100" d="${d}" fill="none" stroke="${color}" stroke-width="1.4" stroke-linecap="round"/>`
        : `<path class="flow-base muted" d="${d}" fill="none" stroke="${color}" stroke-width="1.1" stroke-linecap="round" stroke-dasharray="3 4"/>`;
      if (accent) paths += `<path class="flow-pulse" pathLength="100" d="${d}" fill="none" stroke="${COLORS.green}" stroke-width="2.6" stroke-linecap="round" style="animation-delay:${-(edgeIndex * 0.45).toFixed(2)}s"/>`;
      edgeIndex++;
      paths += `<circle cx="${x1}" cy="${y1}" r="2.6" fill="#fff" stroke="${color}" stroke-width="1.3"/>`;
      paths += `<circle cx="${x2}" cy="${y2}" r="2.6" fill="${color}"/>`;
      if (e.label && x2 - x1 >= e.label.length * 7.5 + 44) {
        // Midpoint of the cubic (t = 0.5).
        const mx = (x1 + 3 * (x1 + dx) + 3 * (x2 - dx) + x2) / 8;
        const my = (y1 + 3 * y1 + 3 * y2 + y2) / 8;
        labels.push(`<span class="flow-pill${accent ? '' : ' muted'}" style="left:${mx}px;top:${my}px">${esc(e.label)}</span>`);
      }
    });
    svg.innerHTML = paths;
    labelLayer.innerHTML = labels.join('');
  }

  /* Labelled progress bar used for precision / recall / error rates. */
  function statBar(label, value, tone = 'green') {
    return `<div class="stat"><div class="stat-head"><span>${esc(label)}</span><b>${pct(value)}</b></div><div class="track"><i class="fill ${tone}" style="width:${clamp01(value) * 100}%"></i></div></div>`;
  }

  /* Benign vs attack split bar. */
  function splitBar(benign, attack) {
    const total = (benign || 0) + (attack || 0);
    if (!total) return '<div class="seg"><i class="seg-empty" style="flex:1"></i></div>';
    const b = benign / total;
    const a = attack / total;
    return `<div class="seg">${b ? `<i class="seg-benign" style="flex:${b}"></i>` : ''}${a ? `<i class="seg-attack" style="flex:${a}"></i>` : ''}</div>`;
  }

  window.UI = { COLORS, ICONS, num, esc, pct, fix, short, clamp01, errorText, drawLineChart, drawConnectors, statBar, splitBar };
})();
