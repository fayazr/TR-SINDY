class_name RoiDialog
extends AcceptDialog
## Interactive ROI selection & spatial calibration dialog.
## Displays the video's first frame; users toggle between drawing the blue
## Region of Interest (ROI) box and drawing a green spatial Calibration Line
## directly on the frame to measure reference pixels -> meters.

signal calibration_applied(roi_box: Array, calib_px: float, calib_m: float)

const MODE_ROI := 0
const MODE_LINE := 1

var _preview_wrap: Control
var _img_rect: TextureRect
var _overlay: Control
var _mode_roi_btn: Button
var _mode_line_btn: Button
var _hint_lbl: Label
var _x1_spin: SpinBox
var _y1_spin: SpinBox
var _x2_spin: SpinBox
var _y2_spin: SpinBox
var _px_spin: SpinBox
var _m_spin: SpinBox
var _scale_lbl: Label

var _mode := MODE_ROI
var _vid_w := 640
var _vid_h := 480
var _dragging := false
var _drag_start := Vector2.ZERO
var _drag_cur := Vector2.ZERO

# Calibration line in video pixel coordinates
var _has_cal_line := false
var _cal_p0 := Vector2.ZERO
var _cal_p1 := Vector2.ZERO
var _saved_has_cal_line := false
var _saved_cal_p0 := Vector2.ZERO
var _saved_cal_p1 := Vector2.ZERO


func _init() -> void:
	title = "ROI & Spatial Calibration"
	min_size = Vector2i(780, 640)
	get_ok_button().text = "Apply Calibration"
	get_ok_button().theme_type_variation = "PrimaryButton"
	add_cancel_button("Cancel")

	var root := VBoxContainer.new()
	root.add_theme_constant_override("separation", 10)
	add_child(root)

	# Tool mode bar: ROI Box | Calibration Line + reset buttons
	var phone := MobileUi.is_phone()
	if phone:
		min_size = Vector2i(340, 560)
	var tool_row: Container = HFlowContainer.new() if phone else HBoxContainer.new()
	tool_row.add_theme_constant_override("separation", 8)
	tool_row.add_theme_constant_override("h_separation", 8)
	tool_row.add_theme_constant_override("v_separation", 8)
	root.add_child(tool_row)

	var mode_track := PanelContainer.new()
	mode_track.add_theme_stylebox_override("panel", UiTheme.box(UiTheme.ELEVATED, 16, Color(0, 0, 0, 0), 0, 3))
	var mode_hb := HBoxContainer.new()
	mode_hb.add_theme_constant_override("separation", 2)
	mode_track.add_child(mode_hb)

	_mode_roi_btn = Button.new()
	_mode_roi_btn.text = "ROI Box"
	_mode_roi_btn.theme_type_variation = "GhostButton"
	_mode_roi_btn.toggle_mode = true
	_mode_roi_btn.pressed.connect(func() -> void: _set_mode(MODE_ROI))
	mode_hb.add_child(_mode_roi_btn)

	_mode_line_btn = Button.new()
	_mode_line_btn.text = "Calibration Line"
	_mode_line_btn.theme_type_variation = "GhostButton"
	_mode_line_btn.toggle_mode = true
	_mode_line_btn.pressed.connect(func() -> void: _set_mode(MODE_LINE))
	mode_hb.add_child(_mode_line_btn)
	tool_row.add_child(mode_track)

	var spacer := Control.new()
	spacer.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	tool_row.add_child(spacer)

	var reset_roi_btn := Button.new()
	reset_roi_btn.text = "Full frame ROI"
	reset_roi_btn.pressed.connect(_reset_full_roi)
	tool_row.add_child(reset_roi_btn)

	var clear_line_btn := Button.new()
	clear_line_btn.text = "Clear line"
	clear_line_btn.pressed.connect(func() -> void:
		_has_cal_line = false
		_overlay.queue_redraw()
		_update_scale_label()
	)
	tool_row.add_child(clear_line_btn)

	_hint_lbl = UiKit.muted_label("Drag on the frame to draw the blue Region of Interest (ROI) box.")
	_hint_lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_hint_lbl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	root.add_child(_hint_lbl)

	var frame_card := UiKit.make_inset(14, 6)
	frame_card.custom_minimum_size = Vector2(0, 272) if phone else Vector2(720, 380)
	frame_card.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	frame_card.size_flags_vertical = Control.SIZE_EXPAND_FILL
	root.add_child(frame_card)

	_preview_wrap = Control.new()
	_preview_wrap.custom_minimum_size = Vector2(0, 260) if phone else Vector2(708, 368)
	_preview_wrap.set_anchors_preset(Control.PRESET_FULL_RECT)
	_preview_wrap.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_preview_wrap.size_flags_vertical = Control.SIZE_EXPAND_FILL
	frame_card.add_child(_preview_wrap)

	_img_rect = TextureRect.new()
	_img_rect.set_anchors_preset(Control.PRESET_FULL_RECT)
	_img_rect.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	_img_rect.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	_preview_wrap.add_child(_img_rect)

	_overlay = Control.new()
	_overlay.name = "RoiOverlay"
	_overlay.set_anchors_preset(Control.PRESET_FULL_RECT)
	_overlay.mouse_filter = Control.MOUSE_FILTER_STOP
	_overlay.mouse_default_cursor_shape = Control.CURSOR_CROSS
	_overlay.draw.connect(_draw_overlay)
	_overlay.resized.connect(_overlay.queue_redraw)
	_overlay.gui_input.connect(_on_overlay_input)
	_preview_wrap.add_child(_overlay)

	# Coordinate spinboxes
	var coord_grid := GridContainer.new()
	coord_grid.columns = 2 if phone else 4
	coord_grid.add_theme_constant_override("h_separation", 10)
	coord_grid.add_theme_constant_override("v_separation", 8)
	root.add_child(coord_grid)

	_x1_spin = _mk_spin(0, 8192, 1, 0)
	_y1_spin = _mk_spin(0, 8192, 1, 0)
	_x2_spin = _mk_spin(1, 8192, 1, 640)
	_y2_spin = _mk_spin(1, 8192, 1, 480)
	coord_grid.add_child(UiKit.form_row("X1", _x1_spin))
	coord_grid.add_child(UiKit.form_row("Y1", _y1_spin))
	coord_grid.add_child(UiKit.form_row("X2", _x2_spin))
	coord_grid.add_child(UiKit.form_row("Y2", _y2_spin))

	# Calibration inputs
	var cal_row := BoxContainer.new()
	cal_row.vertical = phone
	cal_row.add_theme_constant_override("separation", 12)
	root.add_child(cal_row)
	_px_spin = _mk_spin(1.0, 10000.0, 0.5, 100.0)
	# step == min so that values snap to exact multiples (0.1 stays 0.1, not 0.1001)
	_m_spin = _mk_spin(0.0001, 100.0, 0.0001, 0.1)
	_px_spin.value_changed.connect(func(_v: float) -> void: _update_scale_label())
	_m_spin.value_changed.connect(func(_v: float) -> void: _update_scale_label())
	cal_row.add_child(UiKit.form_row("Reference line (px)", _px_spin))
	cal_row.add_child(UiKit.form_row("Known length (m)", _m_spin))

	_scale_lbl = UiKit.caption_label("Scale: 0.001000 m/px")
	root.add_child(_scale_lbl)

	_set_mode(MODE_ROI)
	confirmed.connect(_on_confirmed)


func _set_mode(m: int) -> void:
	_mode = m
	var btns := [_mode_roi_btn, _mode_line_btn]
	for i in btns.size():
		var b: Button = btns[i]
		var active := (i == _mode)
		b.set_pressed_no_signal(active)
		if active:
			var sel := UiTheme.box(UiTheme.PANEL, 13, Color(0, 0, 0, 0), 0, 12)
			sel.shadow_color = Color(0.06, 0.09, 0.14, 0.10)
			sel.shadow_size = 4
			sel.shadow_offset = Vector2(0, 1)
			b.add_theme_stylebox_override("normal", sel)
			b.add_theme_stylebox_override("pressed", sel)
			b.add_theme_stylebox_override("hover_pressed", sel)
			b.add_theme_color_override("font_color", UiTheme.TEXT)
			b.add_theme_color_override("font_pressed_color", UiTheme.TEXT)
			b.add_theme_color_override("font_hover_pressed_color", UiTheme.TEXT)
		else:
			b.remove_theme_stylebox_override("normal")
			b.remove_theme_stylebox_override("pressed")
			b.remove_theme_stylebox_override("hover_pressed")
			b.remove_theme_color_override("font_color")
			b.remove_theme_color_override("font_pressed_color")
			b.remove_theme_color_override("font_hover_pressed_color")
	if _mode == MODE_ROI:
		_hint_lbl.text = "Drag on the frame to draw the blue Region of Interest (ROI) box."
	else:
		_hint_lbl.text = "Drag across a feature of known physical length to draw the green calibration line."


func _reset_full_roi() -> void:
	_x1_spin.value = 0
	_y1_spin.value = 0
	_x2_spin.value = _vid_w
	_y2_spin.value = _vid_h
	_overlay.queue_redraw()
	_update_scale_label()


func _mk_spin(lo: float, hi: float, st: float, val: float) -> SpinBox:
	var sp := SpinBox.new()
	sp.min_value = lo
	sp.max_value = hi
	sp.step = st
	sp.value = val
	sp.value_changed.connect(func(_v: float) -> void:
		if _overlay != null:
			_overlay.queue_redraw()
		if _scale_lbl != null:
			_update_scale_label()
	)
	return sp


func clear_calibration_line() -> void:
	_has_cal_line = false
	_saved_has_cal_line = false
	_cal_p0 = Vector2.ZERO
	_cal_p1 = Vector2.ZERO
	_saved_cal_p0 = Vector2.ZERO
	_saved_cal_p1 = Vector2.ZERO
	if _overlay != null:
		_overlay.queue_redraw()


func open_for_video(png_path: String, w: int, h: int, roi: Array, c_px: float, c_m: float) -> void:
	var new_dims := (w != _vid_w or h != _vid_h)
	_vid_w = maxi(w, 1)
	_vid_h = maxi(h, 1)
	if new_dims:
		_saved_has_cal_line = false
	_has_cal_line = _saved_has_cal_line
	_cal_p0 = _saved_cal_p0
	_cal_p1 = _saved_cal_p1
	_img_rect.texture = UiKit.load_texture_from_png(png_path)
	_x1_spin.max_value = _vid_w - 1
	_y1_spin.max_value = _vid_h - 1
	_x2_spin.max_value = _vid_w
	_y2_spin.max_value = _vid_h
	if roi.size() == 4:
		_x1_spin.value = int(roi[0])
		_y1_spin.value = int(roi[1])
		_x2_spin.value = int(roi[2])
		_y2_spin.value = int(roi[3])
	else:
		_x1_spin.value = 0
		_y1_spin.value = 0
		_x2_spin.value = _vid_w
		_y2_spin.value = _vid_h
	_px_spin.value = maxf(c_px, 1.0)
	_m_spin.value = maxf(c_m, 0.0001)
	_update_scale_label()
	MobileUi.popup_fit(self)
	_overlay.queue_redraw()
	call_deferred("_refresh_preview")


func _refresh_preview() -> void:
	if _img_rect != null:
		_img_rect.queue_redraw()
	if _overlay != null:
		_overlay.queue_redraw()


func _update_scale_label() -> void:
	var mpp := _m_spin.value / maxf(_px_spin.value, 1e-6)
	var line_info := "  ·  Line: %.1f px" % _cal_p0.distance_to(_cal_p1) if _has_cal_line else ""
	_scale_lbl.text = "Scale: %.6f m/px  ·  ROI: %d × %d px%s" % [
		mpp,
		maxi(1, int(_x2_spin.value - _x1_spin.value)),
		maxi(1, int(_y2_spin.value - _y1_spin.value)),
		line_info,
	]


func _image_draw_rect() -> Rect2:
	var sz := _overlay.size
	if sz.x <= 1.0 or sz.y <= 1.0:
		return Rect2(Vector2.ZERO, sz)
	var aspect := float(_vid_w) / float(_vid_h)
	var w := sz.x
	var h := w / aspect
	if h > sz.y:
		h = sz.y
		w = h * aspect
	return Rect2((sz.x - w) * 0.5, (sz.y - h) * 0.5, w, h)


func _screen_to_vid(pos: Vector2, r: Rect2) -> Vector2:
	var nx := clampf((pos.x - r.position.x) / maxf(r.size.x, 1.0), 0.0, 1.0)
	var ny := clampf((pos.y - r.position.y) / maxf(r.size.y, 1.0), 0.0, 1.0)
	return Vector2(nx * float(_vid_w), ny * float(_vid_h))


func _vid_to_screen(vp: Vector2, r: Rect2) -> Vector2:
	return Vector2(
		r.position.x + (vp.x / float(_vid_w)) * r.size.x,
		r.position.y + (vp.y / float(_vid_h)) * r.size.y,
	)


## Tour helper: video pixel -> position in the parent viewport (embedded dialog).
func tour_vid_to_viewport(v: Vector2) -> Vector2:
	var r := _image_draw_rect()
	return Vector2(position) + _overlay.get_global_rect().position + _vid_to_screen(v, r)


## Tour helper: centre of a dialog control in the parent viewport.
func tour_control_pos(c: Control) -> Vector2:
	return Vector2(position) + c.get_global_rect().get_center()


func tour_line_button() -> Button:
	return _mode_line_btn


func tour_set_mode(m: int) -> void:
	_set_mode(m)


## Tour helper: draw the calibration line live between two video pixels.
func tour_set_cal_line(a: Vector2, b: Vector2) -> void:
	_cal_p0 = a
	_cal_p1 = b
	_has_cal_line = a.distance_to(b) >= 2.0
	if _has_cal_line:
		_px_spin.value = snappedf(a.distance_to(b), 0.1)
	_update_scale_label()
	_overlay.queue_redraw()


## Tour helper: the Known length (m) field, and setting it.
func tour_known_field() -> SpinBox:
	return _m_spin


func tour_set_known_m(m: float) -> void:
	_m_spin.value = m
	_update_scale_label()


## Tour helper: press Apply Calibration (same path as a real click).
func tour_apply() -> void:
	_on_confirmed()
	hide()


## Tour helper: set the ROI box live (draws the blue rectangle while dragging).
func tour_set_roi(a: Vector2, b: Vector2) -> void:
	_x1_spin.value = int(round(minf(a.x, b.x)))
	_y1_spin.value = int(round(minf(a.y, b.y)))
	_x2_spin.value = int(round(maxf(a.x, b.x)))
	_y2_spin.value = int(round(maxf(a.y, b.y)))
	_update_scale_label()
	_overlay.queue_redraw()


func _on_overlay_input(ev: InputEvent) -> void:
	var r := _image_draw_rect()
	if ev is InputEventMouseButton and ev.button_index == MOUSE_BUTTON_LEFT:
		if ev.pressed:
			_dragging = true
			_drag_start = ev.position
			_drag_cur = ev.position
		else:
			_dragging = false
			_apply_drag(r)
		_overlay.queue_redraw()
	elif ev is InputEventMouseMotion and _dragging:
		_drag_cur = ev.position
		_apply_drag(r)
		_overlay.queue_redraw()


func _apply_drag(r: Rect2) -> void:
	if r.size.x <= 1.0 or r.size.y <= 1.0:
		return
	var v0 := _screen_to_vid(_drag_start, r)
	var v1 := _screen_to_vid(_drag_cur, r)
	if _mode == MODE_ROI:
		var xa := int(round(minf(v0.x, v1.x)))
		var xb := int(round(maxf(v0.x, v1.x)))
		var ya := int(round(minf(v0.y, v1.y)))
		var yb := int(round(maxf(v0.y, v1.y)))
		if xb - xa >= 4 and yb - ya >= 4:
			_x1_spin.value = xa
			_y1_spin.value = ya
			_x2_spin.value = xb
			_y2_spin.value = yb
			_update_scale_label()
	else:
		var dist := v0.distance_to(v1)
		if dist >= 2.0:
			_cal_p0 = v0
			_cal_p1 = v1
			_has_cal_line = true
			_px_spin.value = snappedf(dist, 0.1)
			_update_scale_label()


func _draw_overlay() -> void:
	var r := _image_draw_rect()
	if r.size.x <= 1.0 or r.size.y <= 1.0:
		return

	# 1. Blue ROI rectangle
	var p_tl := _vid_to_screen(Vector2(minf(_x1_spin.value, _x2_spin.value), minf(_y1_spin.value, _y2_spin.value)), r)
	var p_br := _vid_to_screen(Vector2(maxf(_x1_spin.value, _x2_spin.value), maxf(_y1_spin.value, _y2_spin.value)), r)
	var box := Rect2(p_tl, Vector2(maxf(2.0, p_br.x - p_tl.x), maxf(2.0, p_br.y - p_tl.y)))
	_overlay.draw_rect(box, Color(0.18, 0.42, 0.85, 0.14), true)
	_overlay.draw_rect(box, Color("#2F6BD8"), false, 2.0)

	# 2. Green Calibration Line with tick marks, endpoints, and ink pixel-length pill
	if _has_cal_line:
		var s0 := _vid_to_screen(_cal_p0, r)
		var s1 := _vid_to_screen(_cal_p1, r)
		var cal_col := UiTheme.SUCCESS
		_overlay.draw_line(s0, s1, cal_col, 2.5, true)
		var dir := (s1 - s0)
		var slen := dir.length()
		if slen > 16.0:
			var perp := Vector2(-dir.y, dir.x).normalized() * 5.0
			for frac in [0.25, 0.5, 0.75]:
				var m := s0.lerp(s1, frac)
				_overlay.draw_line(m - perp, m + perp, cal_col, 1.5, true)
		# White-ringed endpoints
		_overlay.draw_circle(s0, 5.5, Color.WHITE)
		_overlay.draw_circle(s0, 3.8, cal_col)
		_overlay.draw_circle(s1, 5.5, Color.WHITE)
		_overlay.draw_circle(s1, 3.8, cal_col)

		# Ink pill badge at midpoint
		var px_len := _cal_p0.distance_to(_cal_p1)
		var txt := "%.1f px" % px_len
		var fnt := UiTheme.make_font(620)
		var tsz := fnt.get_string_size(txt, HORIZONTAL_ALIGNMENT_LEFT, -1, 12)
		var mid := s0.lerp(s1, 0.5) + Vector2(10, -14)
		var pill := Rect2(mid, tsz + Vector2(14, 8))
		var sb := StyleBoxFlat.new()
		sb.bg_color = UiTheme.ACCENT
		sb.set_corner_radius_all(9)
		_overlay.draw_style_box(sb, pill)
		_overlay.draw_string(fnt, pill.position + Vector2(7, tsz.y + 1), txt, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.WHITE)


func _on_confirmed() -> void:
	_saved_has_cal_line = _has_cal_line
	_saved_cal_p0 = _cal_p0
	_saved_cal_p1 = _cal_p1
	var xa := clampi(mini(int(_x1_spin.value), int(_x2_spin.value)), 0, maxi(0, _vid_w - 2))
	var xb := clampi(maxi(int(_x1_spin.value), int(_x2_spin.value)), xa + 2, _vid_w)
	var ya := clampi(mini(int(_y1_spin.value), int(_y2_spin.value)), 0, maxi(0, _vid_h - 2))
	var yb := clampi(maxi(int(_y1_spin.value), int(_y2_spin.value)), ya + 2, _vid_h)
	var roi := [xa, ya, xb, yb]
	calibration_applied.emit(roi, _px_spin.value, _m_spin.value)
