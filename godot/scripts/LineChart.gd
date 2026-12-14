class_name LineChart
extends Control
## Minimal, crisp XY chart: multiple series, nice ticks, legend, optional inverted Y.

var title := ""
var x_label := ""
var y_label := ""
var invert_y := false
var series: Array = []          # [{name, points: PackedVector2Array, color, dashed, markers}]
var markers: Array = []         # [{pos: Vector2, color, label}]
var hover_x := NAN
var empty_text := "No data for this model"

const PAD_L := 44.0
const PAD_R := 10.0
const PAD_T := 40.0
const PAD_B := 30.0


func _ready() -> void:
	custom_minimum_size = Vector2(240, 210)
	mouse_filter = Control.MOUSE_FILTER_PASS
	mouse_exited.connect(func(): hover_x = NAN; queue_redraw())


func set_data(p_series: Array, p_markers: Array = []) -> void:
	series = p_series
	markers = p_markers
	queue_redraw()


func clear() -> void:
	series = []
	markers = []
	queue_redraw()


func _gui_input(e: InputEvent) -> void:
	if e is InputEventMouseMotion:
		hover_x = e.position.x
		queue_redraw()


static func _nice_step(span: float, target: int) -> float:
	if span <= 0.0:
		return 1.0
	var raw := span / maxf(target, 1.0)
	var mag := pow(10.0, floor(log(raw) / log(10.0)))
	var n: float = raw / mag
	var s := 10.0
	if n < 1.5:
		s = 1.0
	elif n < 3.0:
		s = 2.0
	elif n < 7.0:
		s = 5.0
	return s * mag


static func _fmt(v: float, step: float) -> String:
	if abs(v) < step * 1e-6:
		return "0"
	var dec := clampi(int(ceil(-log(step) / log(10.0))), 0, 4)
	return String.num(v, dec)


func _bounds() -> Rect2:
	var lo := Vector2(INF, INF)
	var hi := Vector2(-INF, -INF)
	for s in series:
		for p in s.points:
			if is_finite(p.x) and is_finite(p.y):
				lo = Vector2(min(lo.x, p.x), min(lo.y, p.y))
				hi = Vector2(max(hi.x, p.x), max(hi.y, p.y))
	for m in markers:
		lo = Vector2(min(lo.x, m.pos.x), min(lo.y, m.pos.y))
		hi = Vector2(max(hi.x, m.pos.x), max(hi.y, m.pos.y))
	if lo.x == INF:
		return Rect2(0, 0, 1, 1)
	if hi.x - lo.x < 1e-9:
		lo.x -= 0.5
		hi.x += 0.5
	if hi.y - lo.y < 1e-9:
		lo.y -= 0.5
		hi.y += 0.5
	var my := (hi.y - lo.y) * 0.06
	return Rect2(lo.x, lo.y - my, hi.x - lo.x, hi.y - lo.y + 2.0 * my)


func _pill(font: Font, pos: Vector2, txt: String, fs: int, plot: Rect2) -> void:
	# Ink value pill (style reference): centred above `pos`, kept inside the plot.
	var w := font.get_string_size(txt, HORIZONTAL_ALIGNMENT_LEFT, -1, fs).x + 16.0
	var h := fs + 10.0
	var x := clampf(pos.x - w * 0.5, plot.position.x, plot.end.x - w)
	var y := pos.y - h - 10.0
	if y < plot.position.y - PAD_T + 22.0:
		y = pos.y + 10.0
	draw_style_box(UiTheme.box(UiTheme.ACCENT, int(h * 0.5)), Rect2(x, y, w, h))
	draw_string(font, Vector2(x + 8.0, y + h * 0.5 + fs * 0.36), txt, HORIZONTAL_ALIGNMENT_LEFT, -1, fs, UiTheme.PANEL)


func _draw() -> void:
	var font := get_theme_default_font()
	var fs := get_theme_default_font_size()
	var small := int(fs * 0.82)
	var title_font: Font = get_theme_font("font", "SectionTitle")
	draw_string(title_font, Vector2(0, 16), title, HORIZONTAL_ALIGNMENT_LEFT, -1, int(fs * 0.98), UiTheme.TEXT)
	var plot := Rect2(PAD_L, PAD_T, size.x - PAD_L - PAD_R, size.y - PAD_T - PAD_B)
	if plot.size.x < 20 or plot.size.y < 20:
		return
	var has_data := false
	for sr in series:
		for p in sr.points:
			if is_finite(p.x) and is_finite(p.y):
				has_data = true
				break
	if not has_data:
		# Empty state: say why, on a quiet inset, instead of drawing bare axes.
		draw_style_box(UiTheme.box(UiTheme.ELEVATED, 14), plot)
		draw_string(font, Vector2(plot.position.x, plot.get_center().y + small * 0.36), empty_text, HORIZONTAL_ALIGNMENT_CENTER, plot.size.x, small, UiTheme.TEXT_3)
		return
	var b := _bounds()
	var xs := _nice_step(b.size.x, 5)
	var ys := _nice_step(b.size.y, 4)
	var x0: float = floor(b.position.x / xs) * xs
	var x1: float = ceil(b.end.x / xs) * xs
	var y0: float = floor(b.position.y / ys) * ys
	var y1: float = ceil(b.end.y / ys) * ys
	var to_px := func(p: Vector2) -> Vector2:
		var tx: float = (p.x - x0) / maxf(x1 - x0, 1e-12)
		var ty: float = (p.y - y0) / maxf(y1 - y0, 1e-12)
		if invert_y:
			ty = 1.0 - ty
		return Vector2(plot.position.x + tx * plot.size.x, plot.end.y - ty * plot.size.y)

	# Horizontal hairlines only; x ticks are labels, no vertical rules.
	var gx := x0
	while gx <= x1 + xs * 0.5:
		var px: Vector2 = to_px.call(Vector2(gx, y0))
		draw_string(font, Vector2(px.x - 24, plot.end.y + 18), _fmt(gx, xs), HORIZONTAL_ALIGNMENT_CENTER, 48, small, UiTheme.TEXT_3)
		gx += xs
	var gy := y0
	while gy <= y1 + ys * 0.5:
		var py: Vector2 = to_px.call(Vector2(x0, gy))
		var c := UiTheme.BORDER
		var wdt := 1.0
		if abs(gy) < ys * 1e-6:
			c = Color("#B9C1C9")
		draw_line(Vector2(plot.position.x, py.y), Vector2(plot.end.x, py.y), c, wdt)
		draw_string(font, Vector2(0, py.y + small * 0.36), _fmt(gy, ys), HORIZONTAL_ALIGNMENT_RIGHT, PAD_L - 10, small, UiTheme.TEXT_3)
		gy += ys
	draw_string(font, Vector2(plot.position.x, size.y - 1), x_label, HORIZONTAL_ALIGNMENT_RIGHT, plot.size.x, small, UiTheme.TEXT_2)
	if y_label != "":
		draw_string(font, Vector2(0, PAD_T - 10), y_label, HORIZONTAL_ALIGNMENT_LEFT, -1, small, UiTheme.TEXT_2)

	# Series: first in ink, the rest graphite then muted colours.
	var legend_x := size.x
	var legend_items: Array = []
	for i in series.size():
		var s: Dictionary = series[i]
		var col: Color = s.get("color", UiTheme.SERIES[i % UiTheme.SERIES.size()])
		var pts := PackedVector2Array()
		for p in s.points:
			if is_finite(p.x) and is_finite(p.y):
				pts.append(to_px.call(p))
		if s.get("markers", false):
			for p in pts:
				draw_circle(p, 2.4, Color(col, 0.75))
		elif s.get("line_dots", false) and pts.size() >= 2:
			# Line with a ringed dot at every sample (sweeps of discrete designs).
			draw_polyline(pts, col, 1.8, true)
			for p in pts:
				draw_circle(p, 3.2, UiTheme.PANEL)
				draw_arc(p, 3.2, 0, TAU, 16, col, 1.4, true)
		elif pts.size() >= 2:
			if s.get("dashed", false):
				for k in range(0, pts.size() - 1, 2):
					draw_line(pts[k], pts[k + 1], col, 1.4, true)
			else:
				draw_polyline(pts, col, 2.0 if i == 0 else 1.6, true)
		var nm: String = s.get("name", "")
		if nm != "" and series.size() > 1:
			legend_items.append([nm, col])
	# Legend: right-aligned on the title line.
	for it in legend_items:
		legend_x -= font.get_string_size(it[0], HORIZONTAL_ALIGNMENT_LEFT, -1, small).x + 30.0
	var lx := maxf(legend_x, font.get_string_size(title, HORIZONTAL_ALIGNMENT_LEFT, -1, fs).x + 16.0)
	for it in legend_items:
		draw_line(Vector2(lx, 12), Vector2(lx + 14, 12), it[1], 2.0, true)
		draw_string(font, Vector2(lx + 19, 16), it[0], HORIZONTAL_ALIGNMENT_LEFT, -1, small, UiTheme.TEXT_2)
		lx += font.get_string_size(it[0], HORIZONTAL_ALIGNMENT_LEFT, -1, small).x + 30.0
	for m in markers:
		var mp: Vector2 = to_px.call(m.pos)
		var mc: Color = m.get("color", UiTheme.ACCENT)
		draw_circle(mp, 5.5, UiTheme.PANEL)
		draw_circle(mp, 4.0, mc)
		if m.has("label"):
			draw_string(font, mp + Vector2(9, -7), m.label, HORIZONTAL_ALIGNMENT_LEFT, -1, small, UiTheme.TEXT_2)

	# Hover: vertical rule, ringed dot and an ink value pill (nearest point of the first series).
	if is_finite(hover_x) and hover_x >= plot.position.x and hover_x <= plot.end.x and series.size() > 0:
		var best := -1
		var bd := INF
		var s0: Dictionary = series[0]
		for k in s0.points.size():
			var d: float = abs(to_px.call(s0.points[k]).x - hover_x)
			if d < bd:
				bd = d
				best = k
		if best >= 0:
			var p: Vector2 = s0.points[best]
			var pp: Vector2 = to_px.call(p)
			draw_line(Vector2(pp.x, plot.position.y), Vector2(pp.x, plot.end.y), Color(UiTheme.ACCENT, 0.85), 1.0)
			draw_circle(pp, 6.0, UiTheme.PANEL)
			draw_circle(pp, 4.0, UiTheme.ACCENT)
			_pill(font, pp, "%s,  %s" % [String.num(p.x, 3), String.num(p.y, 4)], small, plot)
