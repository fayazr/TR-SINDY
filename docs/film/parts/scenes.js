@@HELPERS@@

const SW = 1920, SH = 1080;
const MIX = { master: 1, drums: 0.55, bass: 0.8, keys: 1.1, pads: 1, reverb: 0.4, underVO: 0.25 };
const DATA = window.FILM_DATA;
const TL = DATA.timeline;
const DUCK = TL.lines.map(l => [l.start, l.end]);
const ANA = DATA.analysis;
const CLIPS = DATA.clips;
const T0 = {};
for (const sc of TL.scenes) T0[sc.id] = sc.start;
// Split the last scene (export) into export UI + dark outro card on its 2nd line
const lastLines = TL.lines.filter(l => l.scene === 'export');
const T_OUTRO = lastLines.length >= 2 ? lastLines[lastLines.length - 1].start - 0.15 : TL.total - 6.0;
const DUR = Math.ceil((TL.total + 1.8) * 10) / 10;
const POSTER = T0.flow + 2.5;
const BEAT = 0.5;
const PEND = [];
const IMG_CACHE = new Map();

window.duration = DUR;
window.poster = POSTER;
window.stageSize = () => [1920, 1080];

function setClipFrame(el, clipName, frameIdx) {
  const n = CLIPS[clipName] || 1;
  const idx = ((Math.floor(frameIdx) % n) + n) % n;
  const src = `footage/${clipName}/${String(idx).padStart(4, '0')}.jpg`;
  if (el.dataset.src === src) return;
  el.dataset.src = src;
  el.src = src;
  if (!el.complete) {
    PEND.push(new Promise(res => { el.onload = el.onerror = res; }));
  }
}

function drawPolylineChart(svgEl, seriesList, opts = {}) {
  if (!svgEl) return;
  const W = opts.w || 920, H = opts.h || 220;
  const padL = 56, padR = 24, padT = 18, padB = 30;
  const iw = W - padL - padR, ih = H - padT - padB;
  const allY = seriesList.flatMap(s => s.vals);
  let yMin = opts.yMin !== undefined ? opts.yMin : Math.min(...allY);
  let yMax = opts.yMax !== undefined ? opts.yMax : Math.max(...allY);
  if (Math.abs(yMax - yMin) < 1e-9) yMax = yMin + 1;

  let out = '';
  for (let i = 0; i <= 4; i++) {
    const gy = padT + (ih * i) / 4;
    const val = yMax - ((yMax - yMin) * i) / 4;
    out += `<line x1="${padL}" y1="${gy}" x2="${W - padR}" y2="${gy}" stroke="#E1E6EA" stroke-width="1"/>`;
    out += `<text x="${padL - 8}" y="${gy + 4}" text-anchor="end" font-size="12" fill="#68717D" font-family="IBM Plex Mono">${val.toFixed(opts.dec ?? 3)}</text>`;
  }
  for (const s of seriesList) {
    const n = s.vals.length;
    const pts = s.vals.map((v, i) => {
      const x = padL + (iw * i) / Math.max(n - 1, 1);
      const y = padT + ih * (1 - (v - yMin) / (yMax - yMin));
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
    out += `<polyline class="anim-line" data-len="2400" fill="none" stroke="${s.color}" stroke-width="${s.sw || 3}" stroke-linecap="round" stroke-linejoin="round" points="${pts}"/>`;
  }
  svgEl.innerHTML = out;
}

function measure() {
  // Populate real analysis data from Candle-flow-2.mp4
  const k = ANA.kpis;
  $('#in-vmax').textContent = `${k.max_speed_ms.toFixed(3)} m/s`;
  $('#fl-vmax').textContent = `${k.max_speed_ms.toFixed(3)} m/s`;
  $('#k-fl-frames').innerHTML = `${k.frames}<span>fr</span>`;
  $('#k-fl-mean').innerHTML = `${k.mean_speed_ms.toFixed(3)}<span>m/s</span>`;
  $('#k-fl-max').innerHTML = `${k.max_speed_ms.toFixed(3)}<span>m/s</span>`;
  $('#k-si-terms').innerHTML = `${k.sindy_terms}<span>terms</span>`;
  $('#k-si-rmse').innerHTML = `${k.rmse_ms.toFixed(4)}<span>m/s</span>`;
  $('#k-si-mae').innerHTML = `${k.mae_ms.toFixed(4)}<span>m/s</span>`;
  $('#k-si-r2').innerHTML = `${k.r2.toFixed(3)}<span>fit</span>`;
  $('#k-vz-re').innerHTML = `${k.reynolds.toFixed(1)}<span>Re</span>`;
  $('#k-vz-vort').innerHTML = `${k.vort_peak_s.toFixed(1)}<span>1/s</span>`;
  $('#k-vz-ti').innerHTML = `${k.turb_intensity_pct.toFixed(1)}<span>%</span>`;
  $('#k-vz-pod').innerHTML = `${k.pod_top5_pct.toFixed(1)}<span>%</span>`;

  $('#si-eq-u').innerHTML = `<span class="eq-lhs">du/dt =</span> ${ANA.sindy_equations[0].replace(/^du\/dt\s*=\s*/, '')}`;
  $('#si-eq-v').innerHTML = `<span class="eq-lhs">dv/dt =</span> ${ANA.sindy_equations[1].replace(/^dv\/dt\s*=\s*/, '')}`;

  drawPolylineChart($('#svg-rmse'), [
    { vals: ANA.series.rmse, color: '#0E1116', sw: 3.2 },
    { vals: ANA.series.mae, color: '#2F6BD8', sw: 2.5 },
  ], { w: 920, h: 220, yMin: 0, dec: 4 });

  drawPolylineChart($('#svg-pod'), [
    { vals: ANA.series.pod_cum, color: '#0F8A6A', sw: 3.5 },
  ], { w: 760, h: 210, yMin: 0, yMax: 100, dec: 0 });

  drawPolylineChart($('#svg-spec'), [
    { vals: ANA.series.spec_e, color: '#D9480F', sw: 3.2 },
  ], { w: 760, h: 210, dec: 1 });
}

function sceneAlpha(t, a, b, fade = 0.35) {
  if (t < a - fade || t > b + fade) return 0;
  const inA = a === 0 ? 1 : clamp((t - a) / fade, 0, 1);
  const outA = b >= DUR - 0.1 ? 1 : clamp((b - t) / fade, 0, 1);
  return Math.min(inA, outA);
}

function setScene(sel, t, a, b) {
  const el = $(sel);
  const op = sceneAlpha(t, a, b, 0.38);
  el.style.opacity = op.toFixed(4);
  const p = clamp((t - a) / Math.max(b - a, 1), 0, 1);
  const drift = 1.0 + 0.012 * p;
  el.style.transform = `scale(${drift.toFixed(5)})`;
  return op > 0.002;
}

function animLines(svgSel, prog) {
  const lines = document.querySelectorAll(`${svgSel} .anim-line`);
  lines.forEach(ln => {
    const L = 2400;
    ln.style.strokeDasharray = L;
    ln.style.strokeDashoffset = (L * (1 - clamp(prog, 0, 1))).toFixed(1);
  });
}

function collectHits() {
  return [
    [T0.flow, 'ping'],
    [T0.sindy, 'stamp'],
    [T0.viz, 'ping'],
    [T0.ml, 'tag'],
    [T0.export, 'ping'],
    [T_OUTRO, 'end'],
  ];
}

function render(t) {
  // 1. Intro
  if (setScene('#sc-intro', t, 0, T0.flow)) {
    const p = clamp(t / Math.max(T0.flow, 1), 0, 1);
    setClipFrame($('#img-intro-raw'), 'raw', t * 24);
    setClipFrame($('#img-intro-flow'), 'flow', t * 24);
    const blend = clamp((t - 3.6) / 1.4, 0, 1);
    $('#img-intro-flow').style.opacity = blend.toFixed(3);
    $('#in-chip-txt').textContent = blend > 0.5
      ? 'Drishti Vision · Dense Optical Flow Overlay'
      : 'Candle-flow-2.mp4 · 1280×720 · 24 fps';
    $('#in-h1').style.transform = `translateY(${((1 - Ez.out(clamp(t / 0.7, 0, 1))) * 22).toFixed(1)}px)`;
    $('#in-frame').style.transform = `translateY(${((1 - Ez.out(clamp((t - 0.15) / 0.8, 0, 1))) * 28).toFixed(1)}px)`;
  }

  // 2. Optical Flow
  if (setScene('#sc-flow', t, T0.flow, T0.sindy)) {
    const lt = t - T0.flow;
    setClipFrame($('#img-fl-raw'), 'raw', t * 24);
    setClipFrame($('#img-fl-flow'), 'flow', t * 24);
    $('#img-fl-flow').style.opacity = clamp((lt - 2.6) / 1.2, 0, 1).toFixed(3);
    const roiEl = $('#fl-roi-box');
    if (roiEl) {
      const roiIn = Ez.out(clamp((lt - 0.3) / 0.7, 0, 1));
      const roiDim = 1.0 - 0.55 * clamp((lt - 3.6) / 1.0, 0, 1);
      roiEl.style.opacity = (roiIn * roiDim).toFixed(3);
      roiEl.style.transform = `scale(${(0.94 + 0.06 * roiIn).toFixed(4)})`;
    }
    const chips = document.querySelectorAll('#fl-backends .chip');
    const hi = Math.floor(lt / 2.4) % chips.length;
    chips.forEach((c, i) => c.classList.toggle('on', i === 0 || i === hi));
  }

  // 3. SINDy Discovery
  if (setScene('#sc-sindy', t, T0.sindy, T0.viz)) {
    const lt = t - T0.sindy;
    animLines('#svg-rmse', (lt - 0.6) / 2.2);
    const chips = document.querySelectorAll('#si-methods .chip');
    const hi = Math.floor(lt / 1.9) % chips.length;
    chips.forEach((c, i) => c.classList.toggle('on', i === hi));
  }

  // 4. Visualization & Physics
  if (setScene('#sc-viz', t, T0.viz, T0.ml)) {
    const lt = t - T0.viz;
    setClipFrame($('#img-vz-vort'), 'vorticity', t * 24);
    animLines('#svg-pod', (lt - 0.4) / 2.0);
    animLines('#svg-spec', (lt - 1.0) / 2.0);
  }

  // 5. ML Models & Inference
  if (setScene('#sc-ml', t, T0.ml, T0.export)) {
    const lt = t - T0.ml;
    const cards = document.querySelectorAll('#ml-cards .ml-card');
    cards.forEach((c, i) => {
      const p = Ez.out(clamp((lt - i * 0.14) / 0.55, 0, 1));
      c.style.opacity = p.toFixed(3);
      c.style.transform = `translateY(${((1 - p) * 20).toFixed(1)}px)`;
    });
  }

  // 6. Export
  if (setScene('#sc-export', t, T0.export, T_OUTRO)) {
    const lt = t - T0.export;
    document.querySelectorAll('.exp-card').forEach((c, i) => {
      const p = Ez.out(clamp((lt - i * 0.08) / 0.4, 0, 1));
      c.style.opacity = p.toFixed(3);
      c.style.transform = `translateY(${((1 - p) * 14).toFixed(1)}px)`;
    });
  }

  // 7. Outro
  if (setScene('#sc-outro', t, T_OUTRO, DUR)) {
    const lt = t - T_OUTRO;
    const p = Ez.out(clamp(lt / 0.9, 0, 1));
    $('#outro-box').style.transform = `translateY(${((1 - p) * 26).toFixed(1)}px)`;
  }

  // Synced captions
  const cap = $('#caption');
  const active = TL.lines.find(l => t >= l.start - 0.08 && t <= l.end + 0.16);
  if (active) {
    cap.textContent = active.text;
    cap.style.opacity = '1';
  } else {
    cap.style.opacity = '0';
  }
}
