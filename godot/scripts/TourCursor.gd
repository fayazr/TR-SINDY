extends Control
## Crisp vector mouse cursor + click ripple overlay for automated TR_TOUR=1 video capture.

var cursor_pos := Vector2(800, 450)
var _ripple_t := 1.0
var _ripple_pos := Vector2.ZERO
var _dragging := false
var _drag_a := Vector2.ZERO
var _drag_b := Vector2.ZERO


func _ready() -> void:
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	set_anchors_preset(Control.PRESET_FULL_RECT)


func set_pos(p: Vector2) -> void:
	cursor_pos = p
	queue_redraw()


func trigger_click() -> void:
	_ripple_pos = cursor_pos
	_ripple_t = 0.0
	queue_redraw()


func set_drag_rect(active: bool, a: Vector2 = Vector2.ZERO, b: Vector2 = Vector2.ZERO) -> void:
	_dragging = active
	_drag_a = a
	_drag_b = b
	queue_redraw()


func _process(delta: float) -> void:
	if _ripple_t < 1.0:
		_ripple_t = minf(1.0, _ripple_t + delta * 2.8)
		queue_redraw()


func move_to(target: Vector2, frames: int = 16) -> void:
	var start := cursor_pos
	for i in range(1, frames + 1):
		var u := float(i) / float(frames)
		var e := u * u * (3.0 - 2.0 * u)
		set_pos(start.lerp(target, e))
		await get_tree().process_frame


func click_control(ctrl: Control, move_frames: int = 16, hold_frames: int = 8) -> void:
	if ctrl == null or not is_instance_valid(ctrl):
		return
	var r := ctrl.get_global_rect()
	await move_to(r.get_center(), move_frames)
	trigger_click()
	for _i in range(hold_frames):
		await get_tree().process_frame


func wait_frames(n: int) -> void:
	for _i in range(n):
		await get_tree().process_frame


func _draw() -> void:
	if _dragging:
		var rect := Rect2(_drag_a, _drag_b - _drag_a).abs()
		draw_rect(rect, Color(0.18, 0.42, 0.85, 0.14), true)
		draw_rect(rect, Color(0.18, 0.42, 0.85, 0.92), false, 2.5)
	if _ripple_t < 1.0:
		var rad := lerpf(6.0, 34.0, _ripple_t)
		var col := Color(0.18, 0.42, 0.85, (1.0 - _ripple_t) * 0.75)
		draw_arc(_ripple_pos, rad, 0.0, TAU, 32, col, 3.0, true)
	# Crisp white-outlined dark desktop pointer
	var p := cursor_pos
	var pts := PackedVector2Array([
		p,
		p + Vector2(0, 24),
		p + Vector2(6.5, 18.5),
		p + Vector2(11.5, 28),
		p + Vector2(15, 26.2),
		p + Vector2(10, 16.8),
		p + Vector2(17.5, 16.5),
	])
	draw_colored_polygon(pts, Color(0.055, 0.067, 0.086, 1.0))
	var closed := PackedVector2Array(pts)
	closed.append(pts[0])
	draw_polyline(closed, Color(1, 1, 1, 0.98), 2.2, true)
