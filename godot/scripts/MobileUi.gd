class_name MobileUi
extends RefCounted
## Phone shell helpers shared by Drishti Vision and Gathi Track.
## Density scaling (dp), safe-area insets, the frosted ground, the bottom navigation bar
## with drawn icons, the "More" sheet, and single-scroll page flow for portrait phones.

const NAV_H := 68.0          # navigation bar height in dp (Material 3: 64-80)
const RAIL_W := 80.0         # navigation rail width in dp (landscape)
const GLASS_EDGE := Color(1, 1, 1, 0.9)


static func is_phone() -> bool:
	return OS.has_feature("android") or OS.has_feature("ios") or OS.get_environment("TR_MOBILE") == "1"


static func _native() -> bool:
	return OS.has_feature("android") or OS.has_feature("ios")


## Pixels per dp. On a phone this is the screen density (about 3.5 on a QHD+ Galaxy Ultra,
## 2.6 on FHD+). TR_UI_SCALE overrides it for desktop previews.
static func density() -> float:
	var env := OS.get_environment("TR_UI_SCALE").strip_edges()
	if env != "":
		return clampf(float(env), 0.5, 5.0)
	if not _native():
		return 1.0
	# Android's own display scale (what dp means on this phone); Godot's DPI is the panel's physical one.
	if Engine.has_singleton("TRPython"):
		# JNI singletons do not report their methods to has_method(); our plugin always has it.
		var v: Variant = Engine.get_singleton("TRPython").call("display_density")
		var d := float(v) if (v is float or v is int) else 0.0
		if d >= 1.0:
			return clampf(d, 1.0, 5.0)
	var s := DisplayServer.screen_get_scale()
	if s <= 1.01:
		var dpi := DisplayServer.screen_get_dpi()
		if dpi > 0:
			s = float(dpi) / 160.0
	return clampf(s, 1.0, 5.0)


## Lay the UI out in dp: one theme unit becomes one density-independent pixel.
static func apply_density(win: Window) -> float:
	if Engine.has_singleton("TRPython"):
		Engine.get_singleton("TRPython").call("light_system_bars")
	var d := density()
	if absf(win.content_scale_factor - d) > 0.001:
		win.content_scale_factor = d
	return d


## Safe-area insets in dp (status bar, camera cutout, gesture bar) relative to this window.
static func insets(win: Window) -> Dictionary:
	var out := {"top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0}
	var env := OS.get_environment("TR_INSETS").strip_edges()   # preview: "top,bottom"
	if env != "":
		var parts := env.split(",")
		out["top"] = float(parts[0])
		out["bottom"] = float(parts[1]) if parts.size() > 1 else 0.0
		return out
	if not _native():
		return out
	var safe := DisplayServer.get_display_safe_area()
	var wp := DisplayServer.window_get_position()
	var ws := DisplayServer.window_get_size()
	if safe.size.x <= 0 or safe.size.y <= 0 or ws.x <= 0:
		return out
	var f := maxf(win.content_scale_factor, 1.0)
	out["top"] = maxf(0.0, float(safe.position.y - wp.y)) / f
	out["left"] = maxf(0.0, float(safe.position.x - wp.x)) / f
	out["bottom"] = maxf(0.0, float(wp.y + ws.y - safe.end.y)) / f
	out["right"] = maxf(0.0, float(wp.x + ws.x - safe.end.x)) / f
	return out


# ------------------------------------------------------------------
#  Glass styles
# ------------------------------------------------------------------
## Frosted card: translucent white over the lit ground, with a bright glass edge.
static func glass(radius: int = 20, pad: int = 12, alpha: float = 0.62) -> StyleBoxFlat:
	var s := StyleBoxFlat.new()
	s.bg_color = Color(1, 1, 1, alpha)
	s.set_corner_radius_all(radius)
	s.border_color = GLASS_EDGE
	s.set_border_width_all(1)
	s.content_margin_left = pad
	s.content_margin_right = pad
	s.content_margin_top = pad
	s.content_margin_bottom = pad
	s.anti_aliasing = true
	return s


## The lit ground behind the glass: pale sky with soft fields of the site blue, cyan and violet.
class Backdrop extends Control:
	var _tex: Array = []

	func _init() -> void:
		mouse_filter = Control.MOUSE_FILTER_IGNORE
		set_anchors_preset(Control.PRESET_FULL_RECT)
		for c in [Color(0.227, 0.553, 0.871, 0.34), Color(0.30, 0.78, 0.84, 0.26), Color(0.55, 0.49, 0.94, 0.20)]:
			var g := Gradient.new()
			g.set_color(0, c)
			g.set_color(1, Color(c.r, c.g, c.b, 0.0))
			g.add_point(0.45, Color(c.r, c.g, c.b, c.a * 0.45))
			var t := GradientTexture2D.new()
			t.gradient = g
			t.fill = GradientTexture2D.FILL_RADIAL
			t.fill_from = Vector2(0.5, 0.5)
			t.fill_to = Vector2(1.0, 0.5)
			t.width = 256
			t.height = 256
			_tex.append(t)
		resized.connect(queue_redraw)

	func _draw() -> void:
		var s := size
		draw_rect(Rect2(Vector2.ZERO, s), Color("#EDF1F6"))
		var m := maxf(s.x, s.y)
		draw_texture_rect(_tex[0], Rect2(Vector2(-0.45 * m, -0.40 * m), Vector2(1.15 * m, 1.0 * m)), false)
		draw_texture_rect(_tex[1], Rect2(Vector2(s.x - 0.55 * m, 0.25 * s.y), Vector2(1.0 * m, 0.9 * m)), false)
		draw_texture_rect(_tex[2], Rect2(Vector2(-0.35 * m, s.y - 0.55 * m), Vector2(1.0 * m, 0.9 * m)), false)


# ------------------------------------------------------------------
#  Navigation bar / rail
# ------------------------------------------------------------------
## One destination: a drawn 24 dp icon in a pill indicator above a label (Material 3 pattern).
class NavItem extends BaseButton:
	var icon_name := ""
	var label := ""
	var rail := false

	func _init(p_icon: String, p_label: String) -> void:
		icon_name = p_icon
		label = p_label
		toggle_mode = true
		focus_mode = Control.FOCUS_ALL
		custom_minimum_size = Vector2(56, 60)
		size_flags_horizontal = Control.SIZE_EXPAND_FILL
		size_flags_vertical = Control.SIZE_EXPAND_FILL
		mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
		tooltip_text = p_label
		toggled.connect(func(_on: bool) -> void: queue_redraw())

	func _notification(what: int) -> void:
		if what in [NOTIFICATION_MOUSE_ENTER, NOTIFICATION_MOUSE_EXIT, NOTIFICATION_FOCUS_ENTER, NOTIFICATION_FOCUS_EXIT]:
			queue_redraw()

	func _draw() -> void:
		var on := button_pressed
		var font := get_theme_default_font()
		var fs := 12
		var cy := size.y * 0.5 - 9.0
		var pill := Rect2(Vector2(size.x * 0.5 - 28.0, cy - 16.0), Vector2(56, 32))
		if on:
			var sb := StyleBoxFlat.new()
			sb.bg_color = UiTheme.ACCENT
			sb.set_corner_radius_all(16)
			sb.anti_aliasing = true
			draw_style_box(sb, pill)
		elif not MobileUi._native() and (is_hovered() or has_focus()):
			var sh := StyleBoxFlat.new()
			sh.bg_color = Color(0.06, 0.09, 0.14, 0.07)
			sh.set_corner_radius_all(16)
			draw_style_box(sh, pill)
		var col := UiTheme.PANEL if on else UiTheme.TEXT_2
		MobileUi.draw_icon(self, icon_name, pill.get_center(), 22.0, col)
		var tcol := UiTheme.TEXT if on else UiTheme.TEXT_2
		var tw := font.get_string_size(label, HORIZONTAL_ALIGNMENT_CENTER, -1, fs).x
		draw_string(font, Vector2((size.x - tw) * 0.5, pill.end.y + 16.0), label, HORIZONTAL_ALIGNMENT_LEFT, -1, fs, tcol)


## Builds the glass bar. items: Array of [icon, label]. on_select(idx) is called on tap.
static func nav_bar(items: Array, on_select: Callable) -> PanelContainer:
	var bar := PanelContainer.new()
	bar.name = "PhoneNav"
	bar.add_theme_stylebox_override("panel", glass(26, 4, 0.80))
	var box := BoxContainer.new()
	box.name = "Items"
	box.add_theme_constant_override("separation", 0)
	bar.add_child(box)
	var group := ButtonGroup.new()
	for i in items.size():
		var it := NavItem.new(str(items[i][0]), str(items[i][1]))
		it.button_group = group
		var idx := i
		it.pressed.connect(func() -> void: on_select.call(idx))
		box.add_child(it)
	return bar


static func nav_set_rail(bar: PanelContainer, rail: bool) -> void:
	var box: BoxContainer = bar.get_node("Items")
	box.vertical = rail
	box.alignment = BoxContainer.ALIGNMENT_CENTER if rail else BoxContainer.ALIGNMENT_BEGIN
	bar.custom_minimum_size = Vector2(RAIL_W, 0) if rail else Vector2(0, NAV_H)
	for it in box.get_children():
		it.size_flags_vertical = Control.SIZE_SHRINK_CENTER if rail else Control.SIZE_EXPAND_FILL
		it.custom_minimum_size = Vector2(72, 64) if rail else Vector2(56, 60)


## Highlights destination idx without emitting; idx < 0 clears every item.
static func nav_select(bar: PanelContainer, idx: int) -> void:
	if bar == null:
		return
	var box: BoxContainer = bar.get_node("Items")
	for i in box.get_child_count():
		(box.get_child(i) as BaseButton).set_pressed_no_signal(i == idx)
		(box.get_child(i) as Control).queue_redraw()


# ------------------------------------------------------------------
#  Icons: one 2 dp stroke on a 24 dp grid, drawn in code
# ------------------------------------------------------------------
static func draw_icon(ci: CanvasItem, nm: String, c: Vector2, px: float, col: Color) -> void:
	var k := px / 24.0
	var w := 2.0 * k
	var o := c - Vector2(12, 12) * k
	var P := func(x: float, y: float) -> Vector2: return o + Vector2(x, y) * k
	match nm:
		"run":   # play triangle in a rounded frame
			ci.draw_polyline(PackedVector2Array([P.call(8.5, 6), P.call(18, 12), P.call(8.5, 18), P.call(8.5, 6)]), col, w, true)
		"results":   # chart axes and a rising trace
			ci.draw_polyline(PackedVector2Array([P.call(4, 4), P.call(4, 20), P.call(20, 20)]), col, w, true)
			ci.draw_polyline(PackedVector2Array([P.call(7, 16), P.call(11, 11), P.call(14, 14), P.call(19, 7)]), col, w, true)
		"check":   # shield with a tick: reliability
			ci.draw_polyline(PackedVector2Array([P.call(12, 3), P.call(19.5, 6), P.call(19.5, 12), P.call(12, 21),
				P.call(4.5, 12), P.call(4.5, 6), P.call(12, 3)]), col, w, true)
			ci.draw_polyline(PackedVector2Array([P.call(8.5, 12), P.call(11, 14.5), P.call(15.5, 9.5)]), col, w, true)
		"ml":   # three connected nodes
			for pt in [Vector2(6, 7), Vector2(18, 7), Vector2(12, 18)]:
				ci.draw_arc(P.call(pt.x, pt.y), 2.6 * k, 0, TAU, 20, col, w, true)
			ci.draw_line(P.call(8.6, 7), P.call(15.4, 7), col, w, true)
			ci.draw_line(P.call(7.3, 9.3), P.call(10.7, 15.7), col, w, true)
			ci.draw_line(P.call(16.7, 9.3), P.call(13.3, 15.7), col, w, true)
		"more":   # three dots
			for x in [6.0, 12.0, 18.0]:
				ci.draw_circle(P.call(x, 12), 1.9 * k, col, true, -1.0, true)
		"track":   # crosshair over a bubble
			ci.draw_arc(P.call(12, 12), 6.5 * k, 0, TAU, 32, col, w, true)
			for seg in [[12, 2, 12, 6], [12, 18, 12, 22], [2, 12, 6, 12], [18, 12, 22, 12]]:
				ci.draw_line(P.call(seg[0], seg[1]), P.call(seg[2], seg[3]), col, w, true)
			ci.draw_circle(P.call(12, 12), 1.6 * k, col, true, -1.0, true)
		"analysis":   # bars
			for b in [[6, 20, 6, 13], [12, 20, 12, 6], [18, 20, 18, 10]]:
				ci.draw_line(P.call(b[0], b[1]), P.call(b[2], b[3]), col, w * 1.15, true)
			ci.draw_line(P.call(3, 20.5), P.call(21, 20.5), col, w, true)
		"flow":   # stream lines
			for y in [7.0, 12.0, 17.0]:
				var pts := PackedVector2Array()
				for i in 13:
					var x := 3.0 + i * 1.5
					pts.append(P.call(x, y + 1.6 * sin((x - 3.0) / 18.0 * TAU)))
				ci.draw_polyline(pts, col, w, true)
		"tools":   # sliders
			for r in [[5, 8, 19, 8, 14], [5, 16, 19, 16, 9]]:
				ci.draw_line(P.call(r[0], r[1]), P.call(r[2], r[3]), col, w, true)
				ci.draw_circle(P.call(r[4], r[1]), 2.6 * k, UiTheme.PANEL if col != UiTheme.PANEL else UiTheme.ACCENT, true, -1.0, true)
				ci.draw_arc(P.call(r[4], r[1]), 2.6 * k, 0, TAU, 20, col, w, true)
		"chevron":
			ci.draw_polyline(PackedVector2Array([P.call(9, 6), P.call(15, 12), P.call(9, 18)]), col, w, true)
		_:
			ci.draw_arc(c, 8 * k, 0, TAU, 24, col, w, true)


# ------------------------------------------------------------------
#  "More" sheet: scrim + bottom glass sheet of list rows
# ------------------------------------------------------------------
class SheetRow extends BaseButton:
	var title := ""
	var sub := ""

	func _init(p_title: String, p_sub: String) -> void:
		title = p_title
		sub = p_sub
		focus_mode = Control.FOCUS_ALL
		custom_minimum_size = Vector2(0, 60 if p_sub != "" else 52)
		size_flags_horizontal = Control.SIZE_EXPAND_FILL
		mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND

	func _notification(what: int) -> void:
		if what in [NOTIFICATION_MOUSE_ENTER, NOTIFICATION_MOUSE_EXIT, NOTIFICATION_FOCUS_ENTER, NOTIFICATION_FOCUS_EXIT]:
			queue_redraw()

	func _draw() -> void:
		if is_pressed() or (not MobileUi._native() and (is_hovered() or has_focus())):
			var sb := StyleBoxFlat.new()
			sb.bg_color = Color(0.06, 0.09, 0.14, 0.06)
			sb.set_corner_radius_all(14)
			draw_style_box(sb, Rect2(Vector2.ZERO, size))
		var f := get_theme_default_font()
		var bold := get_theme_font("font", "SectionTitle")
		if sub == "":
			draw_string(bold, Vector2(16, size.y * 0.5 + 6), title, HORIZONTAL_ALIGNMENT_LEFT, size.x - 56, 16, UiTheme.TEXT)
		else:
			draw_string(bold, Vector2(16, size.y * 0.5 - 2), title, HORIZONTAL_ALIGNMENT_LEFT, size.x - 56, 16, UiTheme.TEXT)
			draw_string(f, Vector2(16, size.y * 0.5 + 17), sub, HORIZONTAL_ALIGNMENT_LEFT, size.x - 56, 13, UiTheme.TEXT_3)
		MobileUi.draw_icon(self, "chevron", Vector2(size.x - 24, size.y * 0.5), 18.0, UiTheme.TEXT_3)


class Sheet extends Control:
	signal closed()
	var _panel: PanelContainer
	var _list: VBoxContainer
	var bottom_inset := 0.0

	func _init(title: String) -> void:
		set_anchors_preset(Control.PRESET_FULL_RECT)
		visible = false
		mouse_filter = Control.MOUSE_FILTER_STOP
		var scrim := ColorRect.new()
		scrim.color = Color(0.04, 0.06, 0.10, 0.32)
		scrim.set_anchors_preset(Control.PRESET_FULL_RECT)
		scrim.gui_input.connect(func(ev: InputEvent) -> void:
			if (ev is InputEventMouseButton and ev.pressed) or (ev is InputEventScreenTouch and ev.pressed):
				close()
		)
		add_child(scrim)
		_panel = PanelContainer.new()
		var st := MobileUi.glass(26, 14, 0.985)
		st.corner_radius_bottom_left = 0
		st.corner_radius_bottom_right = 0
		_panel.add_theme_stylebox_override("panel", st)
		_panel.anchor_left = 0.0
		_panel.anchor_right = 1.0
		_panel.anchor_top = 1.0
		_panel.anchor_bottom = 1.0
		_panel.grow_vertical = Control.GROW_DIRECTION_BEGIN
		add_child(_panel)
		var vb := VBoxContainer.new()
		vb.add_theme_constant_override("separation", 2)
		_panel.add_child(vb)
		var grab := ColorRect.new()
		grab.color = Color(0.06, 0.09, 0.14, 0.18)
		grab.custom_minimum_size = Vector2(36, 4)
		grab.size_flags_horizontal = Control.SIZE_SHRINK_CENTER
		vb.add_child(grab)
		var t := Label.new()
		t.text = title
		t.theme_type_variation = "SectionTitle"
		t.add_theme_constant_override("line_spacing", 0)
		var tm := MarginContainer.new()
		tm.add_theme_constant_override("margin_left", 16)
		tm.add_theme_constant_override("margin_top", 10)
		tm.add_theme_constant_override("margin_bottom", 6)
		tm.add_child(t)
		vb.add_child(tm)
		_list = VBoxContainer.new()
		_list.add_theme_constant_override("separation", 2)
		vb.add_child(_list)
		var foot := Control.new()
		foot.name = "Foot"
		vb.add_child(foot)

	func add_row(title: String, sub: String, cb: Callable) -> void:
		var r := SheetRow.new(title, sub)
		r.pressed.connect(func() -> void:
			close()
			cb.call()
		)
		_list.add_child(r)

	func open() -> void:
		var foot: Control = _panel.get_child(0).get_node("Foot")
		foot.custom_minimum_size = Vector2(0, bottom_inset + 4.0)
		visible = true
		var h := _panel.get_combined_minimum_size().y
		_panel.offset_bottom = 0.0
		_panel.offset_top = -h + 24.0
		_panel.modulate.a = 0.0
		var tw := create_tween().set_trans(Tween.TRANS_EXPO).set_ease(Tween.EASE_OUT)
		tw.tween_property(_panel, "modulate:a", 1.0, 0.18)
		tw.parallel().tween_property(_panel, "offset_top", -h, 0.22)

	func close() -> void:
		if visible:
			visible = false
			closed.emit()


# ------------------------------------------------------------------
#  Page flow: one vertical scroll for a phone-portrait page
# ------------------------------------------------------------------
## Moves `layout` into a single page-level ScrollContainer and lets inner scroll areas grow
## to their content, so a phone page scrolls as one column (no nested scroll traps).
static func phone_flow(page: Control, layout: Control, on: bool) -> void:
	var outer: ScrollContainer = page.get_node_or_null("PhoneScroll")
	if on:
		if outer == null:
			outer = ScrollContainer.new()
			outer.name = "PhoneScroll"
			outer.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
			outer.vertical_scroll_mode = ScrollContainer.SCROLL_MODE_AUTO
			outer.set_anchors_preset(Control.PRESET_FULL_RECT)
			page.add_child(outer)
		if layout.get_parent() != outer:
			layout.reparent(outer, false)
			layout.set_anchors_preset(Control.PRESET_TOP_LEFT)
			layout.size_flags_horizontal = Control.SIZE_EXPAND_FILL
			layout.size_flags_vertical = Control.SIZE_SHRINK_BEGIN
		for sc in layout.find_children("*", "ScrollContainer", true, false):
			var s := sc as ScrollContainer
			s.vertical_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
			s.mouse_filter = Control.MOUSE_FILTER_PASS
		for pc in layout.find_children("*", "PanelContainer", true, false):
			var p := pc as PanelContainer
			if p.mouse_filter == Control.MOUSE_FILTER_STOP:
				p.mouse_filter = Control.MOUSE_FILTER_PASS
	else:
		if outer != null and layout.get_parent() == outer:
			layout.reparent(page, false)
			layout.set_anchors_preset(Control.PRESET_FULL_RECT)
			layout.offset_left = 0
			layout.offset_top = 0
			layout.offset_right = 0
			layout.offset_bottom = 0
			layout.size_flags_vertical = Control.SIZE_EXPAND_FILL
			outer.queue_free()
		for sc in layout.find_children("*", "ScrollContainer", true, false):
			(sc as ScrollContainer).vertical_scroll_mode = ScrollContainer.SCROLL_MODE_AUTO


## Installs a touch-drag & momentum scroll handler on the phone shell root.
## Godot 4's ScrollContainer does not receive touch drags when the finger starts on a
## PanelContainer, Button, CheckBox, or OptionButton; this handler intercepts vertical
## swipes over any scrollable ScrollContainer while leaving sliders, scrollbars, and
## interactive canvases (VideoCanvas / ROI drawing) untouched.
static func install_touch_scroll(root: Node) -> void:
	if root.get_node_or_null("MobileTouchScroller") != null:
		return
	var scroller := TouchScroller.new()
	scroller.name = "MobileTouchScroller"
	root.add_child(scroller)


class TouchScroller extends Node:
	const DRAG_SLOP := 10.0
	var _active_finger := -1
	var _target: ScrollContainer = null
	var _inertia_target: ScrollContainer = null
	var _start_pos := Vector2.ZERO
	var _last_pos := Vector2.ZERO
	var _dragging := false
	var _vel_y := 0.0
	var _pressed_btn: BaseButton = null

	func _process(delta: float) -> void:
		if _dragging or _inertia_target == null:
			return
		if not is_instance_valid(_inertia_target) or not _inertia_target.is_visible_in_tree():
			_inertia_target = null
			_vel_y = 0.0
			return
		if absf(_vel_y) < 18.0:
			_inertia_target = null
			_vel_y = 0.0
			return
		var sb := _inertia_target.get_v_scroll_bar()
		var max_v := maxi(0, int(sb.max_value - sb.page)) if sb != null else 0
		var next_v := clampi(_inertia_target.scroll_vertical + int(round(_vel_y * delta)), 0, max_v)
		if next_v == _inertia_target.scroll_vertical and (next_v == 0 or next_v == max_v):
			_vel_y = 0.0
			_inertia_target = null
			return
		_inertia_target.scroll_vertical = next_v
		_vel_y *= exp(-delta * 6.5)

	func _input(ev: InputEvent) -> void:
		if ev is InputEventScreenTouch:
			var st := ev as InputEventScreenTouch
			if st.pressed:
				# A button that opens a dialog on release sends that release to the dialog's
				# window, so this scroller never sees it. The same finger pressing again means
				# the old touch is over; without this, scrolling stays dead.
				if st.index == _active_finger:
					_dragging = false
					_on_release()
				if _active_finger == -1:
					_on_press(st.index, st.position)
			elif st.index == _active_finger:
				_on_release()
		elif ev is InputEventScreenDrag:
			var sd := ev as InputEventScreenDrag
			if sd.index == _active_finger:
				_on_drag(sd.position, sd.velocity.y)

	func _on_press(finger: int, pos: Vector2) -> void:
		_inertia_target = null
		_vel_y = 0.0
		_dragging = false
		_pressed_btn = null
		if _is_excluded_control_at(pos):
			_target = null
			return
		var sc := _find_scroll_container_at(get_parent(), pos)
		if sc == null:
			_target = null
			return
		_active_finger = finger
		_target = sc
		_start_pos = pos
		_last_pos = pos
		var hovered := get_viewport().gui_get_hovered_control()
		if hovered is BaseButton:
			_pressed_btn = hovered as BaseButton

	func _on_drag(pos: Vector2, vel_y: float) -> void:
		if _target == null or not is_instance_valid(_target) or not _target.is_visible_in_tree():
			return
		if not _dragging:
			var delta_total := pos - _start_pos
			if absf(delta_total.y) < DRAG_SLOP:
				return
			if absf(delta_total.x) > absf(delta_total.y) * 1.2:
				_target = null
				_active_finger = -1
				return
			_dragging = true
			if _pressed_btn != null and is_instance_valid(_pressed_btn):
				_pressed_btn.release_focus()
			var cancel_ev := InputEventMouseButton.new()
			cancel_ev.button_index = MOUSE_BUTTON_LEFT
			cancel_ev.pressed = false
			cancel_ev.position = Vector2(-10000, -10000)
			get_viewport().push_input(cancel_ev)
		var dy := pos.y - _last_pos.y
		_last_pos = pos
		var sb := _target.get_v_scroll_bar()
		var max_v := maxi(0, int(sb.max_value - sb.page)) if sb != null else 0
		_target.scroll_vertical = clampi(_target.scroll_vertical - int(round(dy)), 0, max_v)
		if absf(vel_y) > 1.0:
			_vel_y = clampf(-vel_y, -3200.0, 3200.0)
		else:
			_vel_y = clampf(-dy * 45.0, -3200.0, 3200.0)
		get_viewport().set_input_as_handled()

	func _on_release() -> void:
		if _dragging and _target != null and is_instance_valid(_target):
			_inertia_target = _target
			get_viewport().set_input_as_handled()
		_active_finger = -1
		_target = null
		_dragging = false
		_pressed_btn = null

	func _is_excluded_control_at(pos: Vector2) -> bool:
		var root := get_parent()
		if root == null:
			return true
		# When attached to the main shell, skip if a modal dialog Window or popup sheet is visible
		# (each dialog Window has its own TouchScroller for its own Viewport).
		if not (root is Window):
			for c in root.get_children():
				if c is Window and (c as Window).visible:
					return true
				if c is MobileUi.Sheet and (c as Control).visible:
					return true
		var hit := _hit_test_excluded(root, pos)
		return hit

	func _hit_test_excluded(node: Node, pos: Vector2) -> bool:
		if node is Control:
			var ctrl := node as Control
			if not ctrl.visible:
				return false
			if ctrl.get_global_rect().has_point(pos):
				if ctrl is HSlider or ctrl is VSlider or ctrl is VScrollBar or ctrl is HScrollBar:
					return true
				if ctrl.name == "RoiOverlay":
					return true
				if ctrl.get_script() != null:
					var sp := str((ctrl.get_script() as Resource).resource_path)
					if sp.ends_with("VideoCanvas.gd"):
						return true
		for i in range(node.get_child_count() - 1, -1, -1):
			if _hit_test_excluded(node.get_child(i), pos):
				return true
		return false

	func _find_scroll_container_at(node: Node, pos: Vector2) -> ScrollContainer:
		if node == null:
			return null
		if node is Control and not (node as Control).visible:
			return null
		for i in range(node.get_child_count() - 1, -1, -1):
			var deeper := _find_scroll_container_at(node.get_child(i), pos)
			if deeper != null:
				return deeper
		if node is ScrollContainer:
			var sc := node as ScrollContainer
			if sc.vertical_scroll_mode != ScrollContainer.SCROLL_MODE_DISABLED and sc.get_global_rect().has_point(pos):
				var sb := sc.get_v_scroll_bar()
				if sb != null and sb.max_value > sb.page + 1.0:
					return sc
		return null


## Wraps an AcceptDialog's user content child in a ScrollContainer once so every
## phone dialog scrolls cleanly when its content exceeds the screen height.
static func _ensure_dialog_scroll(win: Window) -> void:
	if not (win is AcceptDialog):
		return
	if win.get_node_or_null("DialogScroll") != null:
		return
	var content: Control = null
	for c in win.get_children():
		if c is Control:
			content = c as Control
			break
	if content == null:
		return
	var sc := ScrollContainer.new()
	sc.name = "DialogScroll"
	sc.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	sc.vertical_scroll_mode = ScrollContainer.SCROLL_MODE_AUTO
	sc.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	sc.size_flags_vertical = Control.SIZE_EXPAND_FILL
	win.add_child(sc)
	content.reparent(sc, false)
	content.set_anchors_preset(Control.PRESET_TOP_LEFT)
	content.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	content.size_flags_vertical = Control.SIZE_SHRINK_BEGIN
	for pc in content.find_children("*", "PanelContainer", true, false):
		var p := pc as PanelContainer
		if p.mouse_filter == Control.MOUSE_FILTER_STOP:
			p.mouse_filter = Control.MOUSE_FILTER_PASS


## Shows a dialog sized for the phone: full width less a margin, centred between the bars,
## with vertical scrolling and touch-drag scrolling enabled for every dialog window.
static func popup_fit(win: Window) -> void:
	if not is_phone() or win.get_parent() == null:
		win.popup_centered()
		return
	_ensure_dialog_scroll(win)
	install_touch_scroll(win)
	var vp := win.get_parent().get_viewport().get_visible_rect().size
	var ins := insets(win.get_tree().root)
	var top := int(ins["top"] + 52.0)
	var bottom := int(vp.y - ins["bottom"] - 22.0)
	var max_h := maxi(240, bottom - top)
	var w := int(vp.x - 44.0)   # embedded border adds 14 dp each side
	win.min_size = Vector2i(mini(win.min_size.x, w), mini(win.min_size.y, max_h))
	var sc := win.get_node_or_null("DialogScroll") as ScrollContainer
	if sc != null:
		sc.scroll_vertical = 0
		var content_h := 0
		if sc.get_child_count() > 0 and sc.get_child(0) is Control:
			content_h = int((sc.get_child(0) as Control).get_combined_minimum_size().y)
		# Reserve space for AcceptDialog's OK/Cancel button bar & padding (~92 dp)
		var want_h := clampi(content_h + 96, mini(win.min_size.y, max_h), max_h)
		win.popup_centered(Vector2i(w, want_h))
	else:
		win.popup_centered(Vector2i(w, 0))
		if win.size.y > max_h:
			win.size.y = max_h
	win.position.y = clampi(win.position.y, top, maxi(top, bottom - win.size.y))


## Closes the top-most visible embedded dialog under `host`; true if one was closed (Back).
static func close_top_dialog(host: Node) -> bool:
	# An open dropdown closes first; it sits inside its button, not directly under the host.
	for n in host.find_children("*", "PopupMenu", true, false):
		if (n as PopupMenu).visible:
			(n as PopupMenu).hide()
			return true
	for n in host.find_children("*", "OptionButton", true, false):
		var menu := (n as OptionButton).get_popup()
		if menu.visible:
			menu.hide()
			return true
	for i in range(host.get_child_count() - 1, -1, -1):
		var c := host.get_child(i)
		if c is Window and (c as Window).visible:
			(c as Window).hide()
			if c is AcceptDialog:
				(c as AcceptDialog).canceled.emit()
			return true
	return false


## Phone: labels stacked in a column wrap instead of widening the page past the screen.
static func wrap_labels(root: Node) -> void:
	for n in root.find_children("*", "Label", true, false):
		var l := n as Label
		if l.autowrap_mode == TextServer.AUTOWRAP_OFF and not l.clip_text and l.get_parent() is VBoxContainer:
			l.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART


## Phone: Godot's file dialog as one clean column (no favourites/recent side panel), in list view.
static func phone_file_dialog(fd: FileDialog) -> void:
	fd.favorites_enabled = false
	fd.recent_list_enabled = false
	fd.layout_toggle_enabled = false
	fd.file_sort_options_enabled = false
	fd.hidden_files_toggle_enabled = false
	fd.display_mode = FileDialog.DISPLAY_LIST


## Phone: hides the parts of Godot's file dialog that make it wider than the screen (the
## "Path:" caption and storage menu, and the type menu when there is only one type).
static func _slim_file_dialog(fd: FileDialog) -> void:
	var name_edit := fd.get_line_edit()
	for n in fd.get_vbox().find_children("*", "", true, false):
		if n is MenuButton:
			(n as MenuButton).visible = false
		elif n is Label and (n as Label).get_parent() == fd.get_vbox().get_child(0):
			(n as Label).visible = false
		elif n is OptionButton and n.get_parent() == name_edit.get_parent():
			var types := n as OptionButton
			types.fit_to_longest_item = false
			types.clip_text = true
			types.custom_minimum_size.x = 96.0
			types.visible = fd.filters.size() > 1
	name_edit.size_flags_horizontal = Control.SIZE_EXPAND_FILL


## A short file name for a save dialog, taken from the opened video ("Bubbles1.mp4" with
## "_tracks.csv" gives "Bubbles1_tracks.csv"). Names with no meaning use `fallback`.
static func suggest_name(video_path: String, suffix: String, fallback: String) -> String:
	var stem := video_path.uri_decode().get_file().get_slice(":", video_path.uri_decode().get_file().get_slice_count(":") - 1).get_basename()
	var clean := ""
	for ch in stem:
		clean += ch if (ch.is_valid_identifier() or ch.is_valid_int() or ch == "-") else "_"
	clean = clean.lstrip("_").left(40)
	if clean == "" or clean.is_valid_int() or clean.begins_with("picked_"):
		clean = fallback
	return clean + suffix


## Phone save and folder dialogs start in Download, not in the picker's last content:// URI.
static func _start_folder(fd: FileDialog) -> void:
	if not OS.has_feature("android"):
		return
	var dl := OS.get_system_dir(OS.SYSTEM_DIR_DOWNLOADS)
	var cur := fd.current_dir
	if dl != "" and (not cur.begins_with(dl.get_base_dir() + "/") or not DirAccess.dir_exists_absolute(cur)):
		fd.current_dir = dl


## Shows a file dialog filling the screen between the system bars. Opening a video uses the
## native Android picker (it returns a content:// URI the app copies into its cache).
static func popup_file(fd: FileDialog, native_open: bool, save_name: String = "") -> void:
	if not is_phone():
		fd.popup_centered_ratio(0.65)
		return
	fd.use_native_dialog = native_open and OS.has_feature("android") and fd.file_mode in [FileDialog.FILE_MODE_OPEN_FILE, FileDialog.FILE_MODE_OPEN_FILES]
	if fd.use_native_dialog:
		fd.popup_centered()
		return
	var vp := fd.get_parent().get_viewport().get_visible_rect().size
	var ins := insets(fd.get_tree().root)
	var top: float = ins["top"] + 52.0
	var bottom: float = vp.y - ins["bottom"] - 22.0
	fd.min_size = Vector2i(0, 0)
	install_touch_scroll(fd)
	_start_folder(fd)
	if fd.file_mode == FileDialog.FILE_MODE_SAVE_FILE:
		fd.current_file = save_name
	_slim_file_dialog(fd)
	fd.popup(Rect2i(Vector2i(22, int(top)), Vector2i(int(vp.x - 44.0), int(bottom - top))))
