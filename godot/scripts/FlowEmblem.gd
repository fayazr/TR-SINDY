class_name FlowEmblem
extends Control
## Animated 3-streamline Turbulence Realm emblem matching the website hero SVG.
## Desktop-only (hidden on Android/iOS).

const SVG_W := 300.0
const SVG_H := 72.0
const DASH_LEN := 240.0
const PERIOD := 480.0
const DRAW_DUR := 3.6
const DRIFT_DUR := 12.0
const SAMPLES_PER_SEG := 28

var _elapsed: float = 0.0
var _curves: Array[Dictionary] = []


func _init(emblem_size: Vector2 = Vector2(108, 26)) -> void:
	custom_minimum_size = emblem_size
	size_flags_vertical = Control.SIZE_SHRINK_CENTER
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	_build_curves()


func _ready() -> void:
	if OS.get_name() in ["Android", "iOS"]:
		visible = false
		set_process(false)
		return
	set_process(true)


func _process(delta: float) -> void:
	_elapsed += delta
	queue_redraw()


func _build_curves() -> void:
	var defs := [
		{
			"delay": 0.0,
			"width": 1.35,
			"tone": 0,
			"segs": [
				[Vector2(4, 22), Vector2(62, 22), Vector2(92, 10), Vector2(150, 36)],
				[Vector2(150, 36), Vector2(208, 62), Vector2(240, 50), Vector2(296, 50)],
			],
		},
		{
			"delay": 0.35,
			"width": 1.10,
			"tone": 1,
			"segs": [
				[Vector2(4, 36), Vector2(68, 36), Vector2(102, 24), Vector2(150, 36)],
				[Vector2(150, 36), Vector2(198, 48), Vector2(232, 36), Vector2(296, 36)],
			],
		},
		{
			"delay": 0.70,
			"width": 0.95,
			"tone": 2,
			"segs": [
				[Vector2(4, 50), Vector2(62, 50), Vector2(92, 62), Vector2(150, 36)],
				[Vector2(150, 36), Vector2(208, 10), Vector2(240, 22), Vector2(296, 22)],
			],
		},
	]
	_curves.clear()
	for d in defs:
		var pts := PackedVector2Array()
		var lens := PackedFloat32Array()
		var total: float = 0.0
		for si in range(d.segs.size()):
			var seg: Array = d.segs[si]
			var start_i: int = 0 if si == 0 else 1
			for i in range(start_i, SAMPLES_PER_SEG + 1):
				var t: float = float(i) / float(SAMPLES_PER_SEG)
				var p: Vector2 = _cubic(seg[0], seg[1], seg[2], seg[3], t)
				if pts.size() > 0:
					total += pts[pts.size() - 1].distance_to(p)
				pts.append(p)
				lens.append(total)
		_curves.append({
			"pts": pts,
			"lens": lens,
			"total": total,
			"delay": float(d.delay),
			"width": float(d.width),
			"tone": int(d.tone),
		})


static func _cubic(p0: Vector2, p1: Vector2, p2: Vector2, p3: Vector2, t: float) -> Vector2:
	var u: float = 1.0 - t
	return (u * u * u) * p0 + (3.0 * u * u * t) * p1 + (3.0 * u * t * t) * p2 + (t * t * t) * p3


func _curve_color(tone: int) -> Color:
	match tone:
		0:
			return Color(UiTheme.TEXT, 0.90)
		1:
			return Color(UiTheme.TEXT_3, 0.85)
		_:
			return Color(UiTheme.TEXT_3, 0.42)


func _draw() -> void:
	if size.x < 4.0 or size.y < 4.0:
		return
	var sx: float = size.x / SVG_W
	var sy: float = size.y / SVG_H
	var scale_v := Vector2(sx, sy)

	for c in _curves:
		var delay: float = c.delay
		var lt: float = _elapsed - delay
		if lt <= 0.0:
			continue
		var total: float = c.total
		var col: Color = _curve_color(c.tone)
		var w: float = c.width
		var pts: PackedVector2Array = c.pts
		var lens: PackedFloat32Array = c.lens

		if lt < DRAW_DUR:
			var u: float = clampf(lt / DRAW_DUR, 0.0, 1.0)
			var eased: float = 1.0 - pow(1.0 - u, 3.0)
			_draw_subrange(pts, lens, 0.0, total * eased, scale_v, col, w)
		else:
			var drift_t: float = lt - DRAW_DUR
			var offset: float = fposmod(drift_t / DRIFT_DUR, 1.0) * PERIOD
			# Draw all dash intervals [k*PERIOD + offset, k*PERIOD + offset + DASH_LEN] intersecting [0, total]
			var k: int = -1
			while k <= 2:
				var a: float = float(k) * PERIOD + offset
				var b: float = a + DASH_LEN
				if b > 0.0 and a < total:
					_draw_subrange(pts, lens, maxf(a, 0.0), minf(b, total), scale_v, col, w)
				k += 1


func _draw_subrange(
	pts: PackedVector2Array,
	lens: PackedFloat32Array,
	s0: float,
	s1: float,
	scale_v: Vector2,
	col: Color,
	w: float
) -> void:
	if s1 - s0 < 0.5 or pts.size() < 2:
		return
	var out := PackedVector2Array()
	var n := pts.size()
	for i in range(n - 1):
		var l0: float = lens[i]
		var l1: float = lens[i + 1]
		if l1 <= s0:
			continue
		if l0 >= s1:
			break
		var seg_len: float = maxf(l1 - l0, 0.0001)
		if out.is_empty():
			var t0: float = clampf((s0 - l0) / seg_len, 0.0, 1.0)
			out.append(pts[i].lerp(pts[i + 1], t0) * scale_v)
		if l1 >= s1:
			var t1: float = clampf((s1 - l0) / seg_len, 0.0, 1.0)
			out.append(pts[i].lerp(pts[i + 1], t1) * scale_v)
			break
		else:
			out.append(pts[i + 1] * scale_v)
	if out.size() >= 2:
		draw_polyline(out, col, w, true)
		var r: float = w * 0.5
		draw_circle(out[0], r, col)
		draw_circle(out[out.size() - 1], r, col)
