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
const lastLines = TL.lines.filter(l => l.scene === 'export');
const T_OUTRO = lastLines.length >= 2 ? lastLines[lastLines.length - 1].start - 0.15 : TL.total - 6.0;
const DUR = Math.ceil((TL.total + 1.8) * 10) / 10;
const POSTER = T0.flow + 4.5;
const BEAT = 0.5;
const PEND = [];

window.duration = DUR;
window.poster = POSTER;
window.stageSize = () => [1920, 1080];

function setClipFrame(el, clipName, frameIdx, loop = true) {
  const n = CLIPS[clipName] || 1;
  const idx = loop ? (((Math.floor(frameIdx) % n) + n) % n) : clamp(Math.floor(frameIdx), 0, n - 1);
  const src = `footage/${clipName}/${String(idx).padStart(4, '0')}.jpg`;
  if (el.dataset.src === src) return;
  el.dataset.src = src;
  el.src = src;
  if (!el.complete) {
    PEND.push(new Promise(res => { el.onload = el.onerror = res; }));
  }
}

function playTourClip(el, clipName, t, a, b) {
  const n = CLIPS[clipName] || 1;
  const p = clamp((t - a) / Math.max(b - a, 0.1), 0, 1);
  setClipFrame(el, clipName, p * (n - 1), false);
}

function measure() {
  const k = ANA.kpis;
  $('#in-vmax').textContent = `${k.max_speed_ms.toFixed(3)} m/s`;
}

function sceneAlpha(t, a, b, fade = 0.35) {
  if (t < a - fade || t > b + fade) return 0;
  const inA = a === 0 ? 1 : clamp((t - a) / fade, 0, 1);
  const outA = b >= DUR - 0.1 ? 1 : clamp((b - t) / fade, 0, 1);
  return Math.min(inA, outA);
}

function setScene(sel, t, a, b) {
  const el = $(sel);
  const op = sceneAlpha(t, a, b, 0.35);
  el.style.opacity = op.toFixed(4);
  const p = clamp((t - a) / Math.max(b - a, 1), 0, 1);
  el.style.transform = `scale(${(1.0 + 0.008 * p).toFixed(5)})`;
  return op > 0.002;
}

function collectHits() {
  return [
    [T0.flow, 'ping'],
    [T0.sindy, 'stamp'],
    [T0.viz, 'ping'],
    [T0.ml, 'tag'],
    [T0.infer, 'ping'],
    [T0.export, 'ping'],
    [T_OUTRO, 'end'],
  ];
}

function render(t) {
  // 1. Intro
  if (setScene('#sc-intro', t, 0, T0.flow)) {
    setClipFrame($('#img-intro-raw'), 'raw', t * 24, true);
    setClipFrame($('#img-intro-flow'), 'flow', t * 24, true);
    const blend = clamp((t - 3.6) / 1.4, 0, 1);
    $('#img-intro-flow').style.opacity = blend.toFixed(3);
    $('#in-chip-txt').textContent = blend > 0.5
      ? 'Drishti Vision · Dense Optical Flow Overlay'
      : 'Candle-flow-2.mp4 · 1280×720 · 24 fps';
    $('#in-h1').style.transform = `translateY(${((1 - Ez.out(clamp(t / 0.7, 0, 1))) * 22).toFixed(1)}px)`;
    $('#in-frame').style.transform = `translateY(${((1 - Ez.out(clamp((t - 0.15) / 0.8, 0, 1))) * 28).toFixed(1)}px)`;
  }

  // 2. Real App: Setup, ROI & Optical Flow
  if (setScene('#sc-flow', t, T0.flow, T0.sindy)) {
    playTourClip($('#img-tour-setup'), 'tour_setup', t, T0.flow, T0.sindy);
  }

  // 3. Real App: SINDy Discovery
  if (setScene('#sc-sindy', t, T0.sindy, T0.viz)) {
    playTourClip($('#img-tour-sindy'), 'tour_sindy', t, T0.sindy, T0.viz);
  }

  // 4. Real App: Visualization
  if (setScene('#sc-viz', t, T0.viz, T0.ml)) {
    playTourClip($('#img-tour-viz'), 'tour_viz', t, T0.viz, T0.ml);
  }

  // 5. Real App: ML Models (PINN training)
  if (setScene('#sc-ml', t, T0.ml, T0.infer)) {
    playTourClip($('#img-tour-ml'), 'tour_ml', t, T0.ml, T0.infer);
  }

  // 5b. Real App: Inference with the trained PINN
  if (setScene('#sc-infer', t, T0.infer, T0.export)) {
    playTourClip($('#img-tour-infer'), 'tour_infer', t, T0.infer, T0.export);
  }

  // 6. Real App: Export
  if (setScene('#sc-export', t, T0.export, T_OUTRO)) {
    playTourClip($('#img-tour-export'), 'tour_export', t, T0.export, T_OUTRO);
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
