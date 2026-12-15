"""Build Drishti Vision tutorial film.src.html from starter engine + parts + real data."""
import json, pathlib

H = pathlib.Path(__file__).resolve().parent
st = (H / 'starter.html').read_text().split('\n')
seg = lambda a, z: '\n'.join(st[a - 1:z])
helpers = seg(156, 253)
au_head = seg(320, 467)
au_tail = seg(486, 499)
player = seg(503, 543)

tl = json.loads((H / 'vo/timeline.json').read_text())
ana = json.loads((H / 'analysis_data.json').read_text())
clips = {d.name: len(list(d.glob('*.jpg'))) for d in sorted((H / 'footage').iterdir()) if d.is_dir()}
(H / 'data.js').write_text(
    'window.FILM_DATA = ' + json.dumps(dict(timeline=tl, analysis=ana, clips=clips), separators=(',', ':')) + ';\n'
)

scenes = (H / 'parts/scenes.js').read_text().replace('@@HELPERS@@', helpers)
score = (H / 'parts/score.js').read_text()
player = player.replace(
    "window.seek = t => { cur = clamp(+t || 0, 0, DUR); render(cur); return cur; };",
    "window.seek = t => { cur = clamp(+t || 0, 0, DUR); PEND.length = 0; render(cur); return Promise.all(PEND).then(() => cur); };",
)

boot = r"""
const fontsReady = Promise.all([...document.fonts].map(f => f.load().catch(() => {}))).then(() => document.fonts.ready);
window.videoReady = fontsReady.then(() => {
  measure();
  AU.compose(collectHits());
  cur = Q.has('t') ? clamp(+Q.get('t') || 0, 0, DUR) : REC ? 0 : POSTER;
  PEND.length = 0; render(cur);
  return Promise.all(PEND).then(() => {
    document.body.classList.add('ready'); if (REC) document.body.classList.add('rec'); else bindUI();
    requestAnimationFrame(frame);
    document.fonts.addEventListener('loadingdone', () => { measure(); render(cur); });
    return true;
  });
});
"""

html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Drishti Vision · Video Tutorial</title>
<link rel="stylesheet" href="fonts.css">
<style>
{(H / 'parts/film.css').read_text()}
</style>
</head>
<body>
{(H / 'parts/film.body.html').read_text()}
<script src="data.js"></script>
<script>
(() => {{
'use strict';
const Q = new URLSearchParams(location.search), REC = Q.has('record');
{scenes}
{au_head}
{score}
{au_tail}
  return {{ init, start, pump, stop, renderWav, compose }};
}})();
{player}
{boot}
}})();
</script>
</body>
</html>
"""
(H / 'film.src.html').write_text(html)
print('Built Drishti Vision film.src.html · clips:', clips, '· VO total:', tl['total'], 's')
