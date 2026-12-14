class_name ColorLegend
extends Control
## Horizontal colour bar matching studio_cad.gdshader's colormaps.

var title := ""
var unit := ""
var lo := 0.0
var hi := 1.0
var mode := 2   # colormap id: 1 pressure, 2 velocity, 3 stress, 4 wall shear


func _ready() -> void:
	custom_minimum_size = Vector2(300, 64)
	mouse_filter = Control.MOUSE_FILTER_IGNORE


func setup(p_title: String, p_unit: String, p_lo: float, p_hi: float, p_mode: int) -> void:
	title = p_title
	unit = p_unit
	lo = p_lo
	hi = p_hi
	mode = p_mode
	queue_redraw()


const COOLWARM := [Color(0.231, 0.298, 0.753), Color(0.384, 0.510, 0.918), Color(0.553, 0.690, 0.996),
	Color(0.722, 0.816, 0.976), Color(0.867, 0.867, 0.867), Color(0.961, 0.769, 0.678),
	Color(0.957, 0.604, 0.482), Color(0.871, 0.376, 0.302), Color(0.706, 0.016, 0.149)]


static func poly(t: float, c: Array) -> Color:
	var v: Vector3 = c[6]
	for k in range(5, -1, -1):
		v = c[k] + t * v
	return Color(clampf(v.x, 0, 1), clampf(v.y, 0, 1), clampf(v.z, 0, 1))


## Pressure: cool-warm diverging.
static func coolwarm(t: float) -> Color:
	t = clampf(t, 0.0, 1.0) * 8.0
	var i := mini(int(floor(t)), 7)
	return (COOLWARM[i] as Color).lerp(COOLWARM[i + 1], t - i)


## Velocity: viridis.
static func viridis(t: float) -> Color:
	return poly(clampf(t, 0.0, 1.0), [Vector3(0.2777, 0.0054, 0.3341), Vector3(0.1051, 1.4046, 1.3846),
		Vector3(-0.3309, 0.2148, 0.0951), Vector3(-4.6342, -5.7991, -19.3324), Vector3(6.2283, 14.1799, 56.6906),
		Vector3(4.7764, -13.7451, -65.3530), Vector3(-5.4355, 4.6459, 26.3124)])


## Wall shear / skin friction: inferno.
static func inferno(t: float) -> Color:
	return poly(clampf(t, 0.0, 1.0) * 0.94 + 0.04, [Vector3(0.0002189, 0.0016510, -0.0194809),
		Vector3(0.1065134, 0.5639564, 3.9327124), Vector3(11.6024931, -3.9728540, -15.9423941),
		Vector3(-41.7039961, 17.4363989, 44.3541452), Vector3(77.1629357, -33.4023589, -81.8073093),
		Vector3(-71.3194282, 32.6260643, 73.2095199), Vector3(25.1311262, -12.2426690, -23.0703250)])


static func stress(t: float) -> Color:
	t = clampf(t, 0.0, 1.0)
	var a := Color(0.07, 0.10, 0.20)
	var b := Color(0.12, 0.45, 0.80)
	var c := Color(0.98, 0.75, 0.15)
	var d := Color(0.95, 0.20, 0.25)
	if t < 0.4:
		return a.lerp(b, t / 0.4)
	if t < 0.75:
		return b.lerp(c, (t - 0.4) / 0.35)
	return c.lerp(d, (t - 0.75) / 0.25)


## Colormap by id, as in shaders/colormaps.gdshaderinc.
static func cmap(id: int, t: float) -> Color:
	match id:
		1: return coolwarm(t)
		2: return viridis(t)
		3: return stress(t)
		4: return inferno(t)
	return viridis(t)


func _draw() -> void:
	var font := get_theme_default_font()
	var fs := int(get_theme_default_font_size() * 0.85)
	draw_style_box(UiTheme.card(14, 0), Rect2(Vector2.ZERO, size))
	var tf: Font = get_theme_font("font", "SectionTitle")
	draw_string(tf, Vector2(14, 21), title, HORIZONTAL_ALIGNMENT_LEFT, size.x - 90, fs, UiTheme.TEXT)
	draw_string(font, Vector2(14, 21), unit, HORIZONTAL_ALIGNMENT_RIGHT, size.x - 28, fs, UiTheme.TEXT_3)
	var bar := Rect2(14, 30, size.x - 28, 8)
	var n := 96
	for i in n:
		var t := (i + 0.5) / n
		var c := cmap(mode, t)
		draw_rect(Rect2(bar.position.x + bar.size.x * i / n, bar.position.y, bar.size.x / n + 1.0, bar.size.y), c)
	for k in 5:
		var t := k / 4.0
		var x := bar.position.x + bar.size.x * t
		var v := lo + (hi - lo) * t
		var s := _fmt(v)
		var align := HORIZONTAL_ALIGNMENT_CENTER
		var lx := x - 30
		if k == 0:
			align = HORIZONTAL_ALIGNMENT_LEFT
			lx = x
		elif k == 4:
			align = HORIZONTAL_ALIGNMENT_RIGHT
			lx = x - 60
		draw_string(font, Vector2(lx, bar.end.y + 17), s, align, 60, fs, UiTheme.TEXT_2)


func _fmt(v: float) -> String:
	var span: float = abs(hi - lo)
	if span >= 100.0:
		return String.num(v, 0)
	if span >= 1.0:
		return String.num(v, 2)
	if span >= 0.01:
		return String.num(v, 3)
	if v == 0.0:
		return "0"
	var e := floori(log(absf(v)) / log(10.0))
	return "%se%d" % [String.num(v / pow(10.0, e), 1), e]
