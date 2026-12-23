class_name VisualizePage
extends Control
## Visualization & Physics Analysis page:
## Field plots (Quiver, Contour, Streamlines, Vorticity, Strain Rate, Divergence,
## POD, DMD, Animated Heatmap), native Godot Spectrum / POD Energy LineCharts,
## Turbulence Statistics KPIs, and Sampled Data Table.

signal plot_requested(kind: String, frame_idx: int, params: Dictionary)
signal stats_requested(frame_idx: int, nu: float, length_scale: float)
signal table_requested(frame_idx: int)
signal point_probe_requested(x_frac: float, y_frac: float, length_scale: float)
signal line_probe_requested(x0_frac: float, y0_frac: float, x1_frac: float, y1_frac: float, frame_idx: int)

const PLOT_KINDS := [
	["quiver", "Quiver overlay"],
	["contour", "Velocity contour |V|"],
	["stream", "Streamlines"],
	["tracers", "Virtual tracers (Lagrangian)"],
	["vorticity", "Vorticity ω_z"],
	["strain", "Strain rate |S|"],
	["divergence", "Divergence div(V)"],
	["pod", "POD modes"],
	["dmd", "DMD spectrum & modes"],
	["spectrum", "Energy spectra"],
	["heatmap", "Animated heatmap"],
]

const PROBE_MODES := ["View", "Point Probe", "Line Probe"]

var _layout: BoxContainer
var _left_card: PanelContainer
var _main_card: PanelContainer
var _plot_wrap: Control
var _kind_opt: OptionButton
var _frame_sl: Dictionary
var _scale_sl: Dictionary
var _nu_spin: SpinBox
var _len_spin: SpinBox
var _play_btn: Button
var _playing := false
var _play_accum := 0.0
var _plot_in_flight := false
var _n_frames := 1
var _has_flow := false

var _plot_img: TextureRect
var _plot_overlay: Control
var _mode_btns: Array[Button] = []
var _probe_mode := 0            # 0 = View, 1 = Point Probe, 2 = Line Probe
var _probe_hint_lbl: Label
var _has_point_probe := false
var _point_frac := Vector2(0.5, 0.5)
var _has_line_probe := false
var _line_p0 := Vector2.ZERO
var _line_p1 := Vector2.ZERO
var _line_dragging := false

var _legend: ColorLegend
var _spec_chart: LineChart
var _temp_chart: LineChart
var _probe_readout_lbl: Label
var _probe_vel_chart: LineChart
var _probe_aux_chart: LineChart
var _kpi_grid: GridContainer
var _kpi_re: Dictionary
var _kpi_ti: Dictionary
var _kpi_ke: Dictionary
var _kpi_snr: Dictionary
var _table_text: RichTextLabel
var _right_tabs: TabContainer


func _init() -> void:
	set_anchors_preset(Control.PRESET_FULL_RECT)
	size_flags_horizontal = Control.SIZE_EXPAND_FILL
	size_flags_vertical = Control.SIZE_EXPAND_FILL
	_build_ui()


func _build_ui() -> void:
	_layout = BoxContainer.new()
	_layout.vertical = false
	_layout.set_anchors_preset(Control.PRESET_FULL_RECT)
	_layout.add_theme_constant_override("separation", 12)
	add_child(_layout)

	# --- Left controls ---
	_left_card = UiKit.make_card(18, 16)
	_left_card.custom_minimum_size = Vector2(320, 0)
	_left_card.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_layout.add_child(_left_card)

	var lv := VBoxContainer.new()
	lv.add_theme_constant_override("separation", 12)
	_left_card.add_child(lv)

	lv.add_child(UiKit.section_title("Field & spectral view"))
	_kind_opt = OptionButton.new()
	for pair in PLOT_KINDS:
		_kind_opt.add_item(pair[1])
	_kind_opt.item_selected.connect(func(_idx: int) -> void: _request_current_plot())
	lv.add_child(UiKit.form_row("Plot", _kind_opt))

	_frame_sl = UiKit.slider_row("Frame", 1.0, 1.0, 1.0, 1.0, "%.0f")
	(_frame_sl["slider"] as HSlider).drag_ended.connect(func(_changed: bool) -> void: _request_current_plot())
	lv.add_child(_frame_sl["box"])

	var play_row := HBoxContainer.new()
	play_row.add_theme_constant_override("separation", 8)
	_play_btn = Button.new()
	_play_btn.text = "Play"
	_play_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_play_btn.pressed.connect(_toggle_play)
	play_row.add_child(_play_btn)

	var refresh_btn := Button.new()
	refresh_btn.text = "Render"
	refresh_btn.theme_type_variation = "PrimaryButton"
	refresh_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	refresh_btn.pressed.connect(_request_current_plot)
	play_row.add_child(refresh_btn)
	lv.add_child(play_row)

	_scale_sl = UiKit.slider_row("Quiver scale", 0.2, 3.0, 0.1, 1.0, "%.1f×")
	lv.add_child(_scale_sl["box"])

	lv.add_child(HSeparator.new())
	lv.add_child(UiKit.section_title("Turbulence diagnostics"))

	_nu_spin = SpinBox.new()
	_nu_spin.min_value = 0.0000001
	_nu_spin.max_value = 0.1
	_nu_spin.step = 0.000001
	_nu_spin.value = 0.000001
	lv.add_child(UiKit.form_row("Viscosity ν", _nu_spin))

	_len_spin = SpinBox.new()
	_len_spin.min_value = 0.001
	_len_spin.max_value = 100.0
	_len_spin.step = 0.01
	_len_spin.value = 0.1
	lv.add_child(UiKit.form_row("Length L (m)", _len_spin))

	var stats_btn := Button.new()
	stats_btn.text = "Compute turbulence stats"
	stats_btn.pressed.connect(_request_stats)
	lv.add_child(stats_btn)

	var tbl_btn := Button.new()
	tbl_btn.text = "Load velocity table"
	tbl_btn.pressed.connect(func() -> void:
		if _has_flow:
			table_requested.emit(current_frame_idx())
			_right_tabs.current_tab = 2
	)
	lv.add_child(tbl_btn)

	# --- Right visualization card ---
	var right_scroll := ScrollContainer.new()
	right_scroll.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	right_scroll.size_flags_vertical = Control.SIZE_EXPAND_FILL
	right_scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	_layout.add_child(right_scroll)

	var rv := VBoxContainer.new()
	rv.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	rv.size_flags_vertical = Control.SIZE_EXPAND_FILL
	rv.add_theme_constant_override("separation", 12)
	right_scroll.add_child(rv)

	# Turbulence KPI strip
	var kpi_card := UiKit.make_card(18, 14)
	rv.add_child(kpi_card)
	_kpi_grid = GridContainer.new()
	_kpi_grid.columns = 4
	_kpi_grid.add_theme_constant_override("h_separation", 10)
	_kpi_grid.add_theme_constant_override("v_separation", 10)
	kpi_card.add_child(_kpi_grid)
	_kpi_re = UiKit.make_kpi("Reynolds Re", "—", "UL / ν")
	_kpi_ti = UiKit.make_kpi("Turbulence intensity", "—", "u'/U")
	_kpi_ke = UiKit.make_kpi("Mean kinetic energy", "—", "J/kg")
	_kpi_snr = UiKit.make_kpi("Field SNR", "—", "dB")
	_kpi_grid.add_child(_kpi_re["panel"])
	_kpi_grid.add_child(_kpi_ti["panel"])
	_kpi_grid.add_child(_kpi_ke["panel"])
	_kpi_grid.add_child(_kpi_snr["panel"])

	# Main tabbed display: Field Plot | Spectra (Native Charts) | Data Table
	var main_card := UiKit.make_card(18, 14)
	main_card.size_flags_vertical = Control.SIZE_EXPAND_FILL
	main_card.custom_minimum_size = Vector2(0, 620)
	_main_card = main_card
	rv.add_child(main_card)

	_right_tabs = TabContainer.new()
	_right_tabs.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_right_tabs.size_flags_vertical = Control.SIZE_EXPAND_FILL
	main_card.add_child(_right_tabs)

	# Tab 0: Field plot + Probe mode bar + ColorLegend
	var field_tab := VBoxContainer.new()
	field_tab.name = "Field Plot"
	field_tab.add_theme_constant_override("separation", 8)
	_right_tabs.add_child(field_tab)

	var mode_row: BoxContainer = VBoxContainer.new() if MobileUi.is_phone() else HBoxContainer.new()
	mode_row.add_theme_constant_override("separation", 6 if MobileUi.is_phone() else 10)
	field_tab.add_child(mode_row)

	var mode_track := PanelContainer.new()
	mode_track.add_theme_stylebox_override("panel", UiTheme.box(UiTheme.ELEVATED, 14, Color(0, 0, 0, 0), 0, 3))
	var mode_hb := HBoxContainer.new()
	mode_hb.add_theme_constant_override("separation", 2)
	mode_track.add_child(mode_hb)
	for i in PROBE_MODES.size():
		var mb := Button.new()
		mb.text = PROBE_MODES[i]
		mb.theme_type_variation = "GhostButton"
		mb.toggle_mode = true
		var idx := i
		mb.pressed.connect(func() -> void: _set_probe_mode(idx))
		mode_hb.add_child(mb)
		_mode_btns.append(mb)
	mode_row.add_child(mode_track)

	_probe_hint_lbl = UiKit.caption_label("View mode · switch to Point or Line Probe to sample the flow field.")
	_probe_hint_lbl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	if MobileUi.is_phone():
		_probe_hint_lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	else:
		_probe_hint_lbl.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	mode_row.add_child(_probe_hint_lbl)

	var plot_wrap := UiKit.make_inset(14, 6)
	plot_wrap.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	plot_wrap.size_flags_vertical = Control.SIZE_EXPAND_FILL
	plot_wrap.custom_minimum_size = Vector2(0, 470)
	_plot_wrap = plot_wrap
	field_tab.add_child(plot_wrap)

	_plot_img = TextureRect.new()
	_plot_img.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	_plot_img.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	_plot_img.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_plot_img.size_flags_vertical = Control.SIZE_EXPAND_FILL
	plot_wrap.add_child(_plot_img)

	_plot_overlay = Control.new()
	_plot_overlay.set_anchors_preset(Control.PRESET_FULL_RECT)
	_plot_overlay.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_plot_overlay.draw.connect(_draw_probe_overlay)
	_plot_overlay.gui_input.connect(_on_probe_overlay_input)
	_plot_img.add_child(_plot_overlay)

	_set_probe_mode(0)

	_legend = ColorLegend.new()
	_legend.visible = false
	field_tab.add_child(_legend)

	# Tab 1: Native Godot Spectral & POD LineCharts
	var spec_tab := VBoxContainer.new()
	spec_tab.name = "Spectra & Modes"
	spec_tab.add_theme_constant_override("separation", 14)
	_right_tabs.add_child(spec_tab)

	_spec_chart = LineChart.new()
	_spec_chart.title = "Spatial energy spectrum E(k)"
	_spec_chart.x_label = "wavenumber k"
	_spec_chart.y_label = "E(k)"
	_spec_chart.custom_minimum_size = Vector2(260, 210)
	_spec_chart.empty_text = "Select 'Energy spectra' or 'POD modes' to populate native charts"
	spec_tab.add_child(_spec_chart)

	_temp_chart = LineChart.new()
	_temp_chart.title = "Temporal power spectrum P(f)"
	_temp_chart.x_label = "frequency (Hz)"
	_temp_chart.y_label = "PSD"
	_temp_chart.custom_minimum_size = Vector2(260, 210)
	_temp_chart.empty_text = "Run optical flow to inspect temporal spectra"
	spec_tab.add_child(_temp_chart)

	# Tab 2: Velocity data table
	_table_text = RichTextLabel.new()
	_table_text.name = "Data Table"
	_table_text.selection_enabled = true
	_table_text.add_theme_font_override("normal_font", UiTheme.mono_font())
	_table_text.add_theme_font_size_override("normal_font_size", 12)
	_table_text.add_theme_color_override("default_color", UiTheme.TEXT)
	_table_text.text = "Click 'Load velocity table' to inspect sampled (x, y, u, v, predicted) values."
	_right_tabs.add_child(_table_text)

	# Tab 3: Virtual Point & Line Probes
	var probe_tab := VBoxContainer.new()
	probe_tab.name = "Probes"
	probe_tab.add_theme_constant_override("separation", 10)
	_right_tabs.add_child(probe_tab)

	var readout_inset := UiKit.make_inset(12, 10)
	probe_tab.add_child(readout_inset)
	_probe_readout_lbl = Label.new()
	_probe_readout_lbl.text = "No probe sampled yet · select Point Probe or Line Probe on the Field Plot tab."
	_probe_readout_lbl.add_theme_font_override("font", UiTheme.mono_font())
	_probe_readout_lbl.add_theme_font_size_override("font_size", 12)
	_probe_readout_lbl.add_theme_color_override("font_color", UiTheme.TEXT)
	_probe_readout_lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	readout_inset.add_child(_probe_readout_lbl)

	_probe_vel_chart = LineChart.new()
	_probe_vel_chart.title = "Probe velocity components"
	_probe_vel_chart.x_label = "t (s)"
	_probe_vel_chart.y_label = "m/s"
	_probe_vel_chart.custom_minimum_size = Vector2(260, 210)
	_probe_vel_chart.empty_text = "Click (Point Probe) or drag (Line Probe) on the Field Plot"
	probe_tab.add_child(_probe_vel_chart)

	_probe_aux_chart = LineChart.new()
	_probe_aux_chart.title = "Probe vorticity / speed profile"
	_probe_aux_chart.x_label = "t (s)"
	_probe_aux_chart.y_label = "1/s"
	_probe_aux_chart.custom_minimum_size = Vector2(260, 210)
	_probe_aux_chart.empty_text = "Point probe shows ω_z(t); Line probe shows |V|(s)"
	probe_tab.add_child(_probe_aux_chart)


func set_mobile(is_mobile: bool) -> void:
	_layout.vertical = is_mobile
	_left_card.custom_minimum_size = Vector2(0, 0) if is_mobile else Vector2(320, 0)
	_kpi_grid.columns = 2 if is_mobile else 4
	MobileUi.phone_flow(self, _layout, is_mobile and MobileUi.is_phone())
	# Phone portrait: a landscape plot fills the width without a tall letterbox.
	var phone := is_mobile and MobileUi.is_phone()
	_main_card.custom_minimum_size = Vector2(0, 0) if phone else Vector2(0, 620)
	_plot_wrap.custom_minimum_size = Vector2(0, 300) if phone else Vector2(0, 470)
	# Phone: results lead, the controls follow underneath.
	_layout.move_child(_left_card, -1 if (is_mobile and MobileUi.is_phone()) else 0)


func set_flow_available(n_frames: int) -> void:
	_has_flow = n_frames > 0
	_n_frames = maxi(n_frames, 1)
	var sl: HSlider = _frame_sl["slider"]
	sl.min_value = 1
	sl.max_value = _n_frames
	sl.value = clampf(sl.value, 1.0, float(_n_frames))
	if _has_flow:
		_request_current_plot()
		_request_stats()
	else:
		_playing = false
		_play_btn.text = "Play"
		_plot_in_flight = false
		_plot_img.texture = null
		_legend.visible = false
		_has_point_probe = false
		_has_line_probe = false
		_line_dragging = false
		_plot_overlay.queue_redraw()
		_spec_chart.clear()
		_temp_chart.clear()
		_probe_vel_chart.clear()
		_probe_aux_chart.clear()
		_probe_readout_lbl.text = "No probe sampled yet · select Point Probe or Line Probe on the Field Plot tab."
		UiKit.set_kpi_value(_kpi_re, "—", "", "UL / ν")
		UiKit.set_kpi_value(_kpi_ti, "—", "", "u'/U")
		UiKit.set_kpi_value(_kpi_ke, "—", "", "J/kg")
		UiKit.set_kpi_value(_kpi_snr, "—", "", "dB")


func current_frame_idx() -> int:
	return maxi(0, int((_frame_sl["slider"] as HSlider).value) - 1)


func current_kind() -> String:
	var idx := clampi(_kind_opt.selected, 0, PLOT_KINDS.size() - 1)
	return PLOT_KINDS[idx][0]


func _request_current_plot() -> void:
	if not _has_flow:
		return
	var kind := current_kind()
	if kind == "spectrum":
		_right_tabs.current_tab = 1
	else:
		_right_tabs.current_tab = 0
	_plot_in_flight = true
	plot_requested.emit(kind, current_frame_idx(), {"scale": (_scale_sl["slider"] as HSlider).value})


func on_plot_error() -> void:
	_plot_in_flight = false
	if _playing:
		_playing = false
		_play_btn.text = "Play"


func _request_stats() -> void:
	if not _has_flow:
		return
	stats_requested.emit(current_frame_idx(), _nu_spin.value, _len_spin.value)


func _toggle_play() -> void:
	_playing = not _playing
	_play_btn.text = "Pause" if _playing else "Play"


func _process(delta: float) -> void:
	if not _playing or not _has_flow or _n_frames <= 1 or _plot_in_flight:
		return
	_play_accum += delta
	if _play_accum >= 0.35:
		_play_accum = 0.0
		var sl: HSlider = _frame_sl["slider"]
		var nxt := int(sl.value) + 1
		if nxt > _n_frames:
			nxt = 1
		sl.value = nxt
		_request_current_plot()


func on_plot_result(kind: String, res: Dictionary) -> void:
	_plot_in_flight = false
	if res.has("png"):
		_plot_img.texture = UiKit.load_texture_from_png(str(res["png"]))
	if res.has("legend") and res["legend"] is Dictionary:
		var lg: Dictionary = res["legend"]
		_legend.visible = true
		_legend.setup(
			str(lg.get("title", "")),
			str(lg.get("unit", "")),
			float(lg.get("lo", 0.0)),
			float(lg.get("hi", 1.0)),
			int(lg.get("mode", 2)),
		)
	else:
		_legend.visible = false

	if kind == "spectrum":
		var sk: Array = res.get("spatial_k", [])
		var se: Array = res.get("spatial_E", [])
		var pts1 := PackedVector2Array()
		for i in mini(sk.size(), se.size()):
			pts1.append(Vector2(float(sk[i]), float(se[i])))
		_spec_chart.title = "Spatial energy spectrum E(k)"
		_spec_chart.x_label = "k (1/m)"
		_spec_chart.y_label = "E(k)"
		_spec_chart.set_data([{"name": "E(k)", "points": pts1, "color": UiTheme.ACCENT}])

		var tf: Array = res.get("temporal_f", [])
		var tp: Array = res.get("temporal_P", [])
		var pts2 := PackedVector2Array()
		for i in mini(tf.size(), tp.size()):
			pts2.append(Vector2(float(tf[i]), float(tp[i])))
		_temp_chart.title = "Temporal power spectrum P(f)"
		_temp_chart.x_label = "Hz"
		_temp_chart.y_label = "PSD"
		_temp_chart.set_data([{"name": "PSD", "points": pts2, "color": UiTheme.ACCENT}])
	elif kind == "pod" and res.has("cumulative_energy"):
		var cum: Array = res["cumulative_energy"]
		var eng: Array = res.get("energy_fraction", [])
		var p_cum := PackedVector2Array()
		var p_eng := PackedVector2Array()
		for i in cum.size():
			p_cum.append(Vector2(float(i + 1), float(cum[i]) * 100.0))
			if i < eng.size():
				p_eng.append(Vector2(float(i + 1), float(eng[i]) * 100.0))
		_spec_chart.title = "POD cumulative energy (%)"
		_spec_chart.x_label = "mode"
		_spec_chart.y_label = "%"
		_spec_chart.set_data([
			{"name": "Cumulative", "points": p_cum, "color": UiTheme.ACCENT, "line_dots": true},
			{"name": "Mode", "points": p_eng, "color": Color("#8A949F")},
		])


func on_stats_result(st: Dictionary) -> void:
	var re := float(st.get("reynolds_number", st.get("Re", 0.0)))
	var ti := float(st.get("turbulence_intensity", 0.0)) * 100.0
	var ke := float(st.get("mean_ke", 0.0))
	var snr := float(st.get("snr_db", 0.0))
	UiKit.set_kpi_value(_kpi_re, "%.1f" % re, "", "Re = UL/ν")
	UiKit.set_kpi_value(_kpi_ti, "%.1f" % ti, "%", "fluctuation")
	UiKit.set_kpi_value(_kpi_ke, "%.4f" % ke, "J/kg", "0.5 |V|²")
	UiKit.set_kpi_value(_kpi_snr, "%.1f" % snr, "dB", "Laplacian est.")


func on_table_result(res: Dictionary) -> void:
	var rows: Array = res.get("rows", [])
	var lines: Array[String] = [
		"Frame %d  (%d sampled of %d pixels)" % [int(res.get("frame_idx", 0)) + 1, rows.size(), int(res.get("total_pixels", 0))],
		"",
		"   x     y         u           v        |V|       pred_u      pred_v",
		"-----------------------------------------------------------------------",
	]
	for r in rows:
		var pu := "%10.4f" % float(r["pred_u"]) if r.has("pred_u") else "         —"
		var pv := "%10.4f" % float(r["pred_v"]) if r.has("pred_v") else "         —"
		lines.append("%4d  %4d  %10.4f  %10.4f  %9.4f  %s  %s" % [
			int(r.get("x", 0)), int(r.get("y", 0)),
			float(r.get("u", 0.0)), float(r.get("v", 0.0)), float(r.get("speed", 0.0)),
			pu, pv,
		])
	_table_text.text = "\n".join(lines)


# ------------------------------------------------------------------
#  Virtual Point & Line Probe Overlay + Results
# ------------------------------------------------------------------
func _set_probe_mode(mode: int) -> void:
	_probe_mode = clampi(mode, 0, PROBE_MODES.size() - 1)
	for i in _mode_btns.size():
		var b := _mode_btns[i]
		b.set_pressed_no_signal(i == _probe_mode)
		if i == _probe_mode:
			var sel := UiTheme.box(UiTheme.PANEL, 11, Color(0, 0, 0, 0), 0, 10)
			sel.shadow_color = Color(0.06, 0.09, 0.14, 0.10)
			sel.shadow_size = 3
			sel.shadow_offset = Vector2(0, 1)
			b.add_theme_stylebox_override("normal", sel)
			b.add_theme_stylebox_override("pressed", sel)
			b.add_theme_stylebox_override("hover_pressed", sel)
			b.add_theme_color_override("font_color", UiTheme.TEXT)
			b.add_theme_color_override("font_pressed_color", UiTheme.TEXT)
		else:
			b.remove_theme_stylebox_override("normal")
			b.remove_theme_stylebox_override("pressed")
			b.remove_theme_stylebox_override("hover_pressed")
			b.remove_theme_color_override("font_color")
			b.remove_theme_color_override("font_pressed_color")
	if _plot_overlay != null:
		_plot_overlay.mouse_filter = Control.MOUSE_FILTER_IGNORE if _probe_mode == 0 else Control.MOUSE_FILTER_STOP
		_plot_overlay.mouse_default_cursor_shape = Control.CURSOR_ARROW if _probe_mode == 0 else Control.CURSOR_CROSS
		_plot_overlay.queue_redraw()
	if _probe_hint_lbl != null:
		match _probe_mode:
			0:
				_probe_hint_lbl.text = "View mode · switch to Point or Line Probe to sample the flow field."
			1:
				_probe_hint_lbl.text = "Point Probe · click anywhere on the plot to extract u(t), v(t), ω_z(t), f_dom, and St."
			2:
				_probe_hint_lbl.text = "Line Probe · click and drag across the plot to sample a velocity profile."


func _image_draw_rect() -> Rect2:
	var sz := _plot_overlay.size
	if _plot_img.texture == null:
		return Rect2(Vector2.ZERO, sz)
	var tsz := _plot_img.texture.get_size()
	if tsz.x <= 0.0 or tsz.y <= 0.0:
		return Rect2(Vector2.ZERO, sz)
	var s := minf(sz.x / tsz.x, sz.y / tsz.y)
	var draw_sz := tsz * s
	var off := (sz - draw_sz) * 0.5
	return Rect2(off, draw_sz)


func _pos_to_frac(pos: Vector2) -> Vector2:
	var r := _image_draw_rect()
	var fx := clampf((pos.x - r.position.x) / maxf(r.size.x, 1.0), 0.0, 1.0)
	var fy := clampf((pos.y - r.position.y) / maxf(r.size.y, 1.0), 0.0, 1.0)
	return Vector2(fx, fy)


func _frac_to_pos(f: Vector2) -> Vector2:
	var r := _image_draw_rect()
	return Vector2(r.position.x + f.x * r.size.x, r.position.y + f.y * r.size.y)


func _on_probe_overlay_input(ev: InputEvent) -> void:
	if not _has_flow or _probe_mode == 0:
		return
	if ev is InputEventMouseButton and ev.button_index == MOUSE_BUTTON_LEFT:
		var mb: InputEventMouseButton = ev
		if _probe_mode == 1 and mb.pressed:
			_point_frac = _pos_to_frac(mb.position)
			_has_point_probe = true
			_plot_overlay.queue_redraw()
			point_probe_requested.emit(_point_frac.x, _point_frac.y, _len_spin.value)
		elif _probe_mode == 2:
			if mb.pressed:
				_line_p0 = _pos_to_frac(mb.position)
				_line_p1 = _line_p0
				_line_dragging = true
				_has_line_probe = true
				_plot_overlay.queue_redraw()
			elif _line_dragging:
				_line_p1 = _pos_to_frac(mb.position)
				_line_dragging = false
				_plot_overlay.queue_redraw()
				if _frac_to_pos(_line_p0).distance_to(_frac_to_pos(_line_p1)) >= 4.0:
					line_probe_requested.emit(
						_line_p0.x, _line_p0.y, _line_p1.x, _line_p1.y, current_frame_idx()
					)
	elif ev is InputEventMouseMotion and _probe_mode == 2 and _line_dragging:
		_line_p1 = _pos_to_frac((ev as InputEventMouseMotion).position)
		_plot_overlay.queue_redraw()


func _draw_probe_overlay() -> void:
	if _has_point_probe:
		var p := _frac_to_pos(_point_frac)
		var arm := 11.0
		# White halo for contrast over any colormap
		_plot_overlay.draw_line(p - Vector2(arm, 0), p + Vector2(arm, 0), Color(1, 1, 1, 0.92), 3.4, true)
		_plot_overlay.draw_line(p - Vector2(0, arm), p + Vector2(0, arm), Color(1, 1, 1, 0.92), 3.4, true)
		_plot_overlay.draw_circle(p, 5.5, Color(1, 1, 1, 0.92))
		# Crisp ink crosshair
		_plot_overlay.draw_line(p - Vector2(arm, 0), p + Vector2(arm, 0), UiTheme.ACCENT, 1.6, true)
		_plot_overlay.draw_line(p - Vector2(0, arm), p + Vector2(0, arm), UiTheme.ACCENT, 1.6, true)
		_plot_overlay.draw_arc(p, 5.0, 0.0, TAU, 20, Color("#D9480F"), 1.8, true)

	if _has_line_probe:
		var a := _frac_to_pos(_line_p0)
		var b := _frac_to_pos(_line_p1)
		_plot_overlay.draw_line(a, b, Color(1, 1, 1, 0.9), 4.0, true)
		_plot_overlay.draw_line(a, b, Color("#2F6BD8"), 2.0, true)
		for pt in [a, b]:
			_plot_overlay.draw_circle(pt, 5.0, Color(1, 1, 1, 0.95))
			_plot_overlay.draw_circle(pt, 3.2, Color("#2F6BD8"))


func on_point_probe_result(res: Dictionary) -> void:
	var t_arr: Array = res.get("t", [])
	var u_arr: Array = res.get("u", [])
	var v_arr: Array = res.get("v", [])
	var s_arr: Array = res.get("speed", [])
	var w_arr: Array = res.get("vorticity", [])
	var n := mini(t_arr.size(), mini(u_arr.size(), v_arr.size()))

	var p_u := PackedVector2Array()
	var p_v := PackedVector2Array()
	var p_s := PackedVector2Array()
	var p_w := PackedVector2Array()
	for i in n:
		var ti := float(t_arr[i])
		p_u.append(Vector2(ti, float(u_arr[i])))
		p_v.append(Vector2(ti, float(v_arr[i])))
		if i < s_arr.size():
			p_s.append(Vector2(ti, float(s_arr[i])))
		if i < w_arr.size():
			p_w.append(Vector2(ti, float(w_arr[i])))

	var xm := float(res.get("x_m", 0.0))
	var ym := float(res.get("y_m", 0.0))
	var px := int(res.get("px", 0))
	var py := int(res.get("py", 0))
	var f_dom := float(res.get("f_dom_hz", 0.0))
	var st := float(res.get("strouhal", 0.0))
	var summary := "Point Probe  (x=%.4f m, y=%.4f m) [px %d,%d]  ·  f_dom = %.3f Hz  ·  St = %.3f" % [
		xm, ym, px, py, f_dom, st
	]
	_probe_readout_lbl.text = summary
	_probe_hint_lbl.text = summary + "  (open Probes tab)"

	_probe_vel_chart.title = "Point probe velocity u(t), v(t), |V|(t)"
	_probe_vel_chart.x_label = "t (s)"
	_probe_vel_chart.y_label = "m/s"
	_probe_vel_chart.set_data([
		{"name": "|V|", "points": p_s, "color": UiTheme.ACCENT},
		{"name": "u", "points": p_u, "color": Color("#2F6BD8")},
		{"name": "v", "points": p_v, "color": Color("#D9480F")},
	])

	_probe_aux_chart.title = "Point probe vorticity ω_z(t)"
	_probe_aux_chart.x_label = "t (s)"
	_probe_aux_chart.y_label = "1/s"
	_probe_aux_chart.set_data([
		{"name": "ω_z", "points": p_w, "color": Color("#0F8A6A")},
	])


func on_line_probe_result(res: Dictionary) -> void:
	var s_arr: Array = res.get("s_m", [])
	var u_arr: Array = res.get("u", [])
	var v_arr: Array = res.get("v", [])
	var spd_arr: Array = res.get("speed", [])
	var n := mini(s_arr.size(), mini(u_arr.size(), v_arr.size()))

	var p_u := PackedVector2Array()
	var p_v := PackedVector2Array()
	var p_s := PackedVector2Array()
	for i in n:
		var si := float(s_arr[i])
		p_u.append(Vector2(si, float(u_arr[i])))
		p_v.append(Vector2(si, float(v_arr[i])))
		if i < spd_arr.size():
			p_s.append(Vector2(si, float(spd_arr[i])))

	var length_m := float(res.get("length_m", 0.0))
	var mean_s := float(res.get("mean_speed", 0.0))
	var peak_s := float(res.get("peak_speed", 0.0))
	var fidx := int(res.get("frame_idx", 0))
	var summary := "Line Probe (Frame %d)  ·  Length = %.4f m  ·  Mean |V| = %.4f m/s  ·  Peak |V| = %.4f m/s" % [
		fidx + 1, length_m, mean_s, peak_s
	]
	_probe_readout_lbl.text = summary
	_probe_hint_lbl.text = summary + "  (open Probes tab)"

	_probe_vel_chart.title = "Line probe velocity profile u(s), v(s), |V|(s)"
	_probe_vel_chart.x_label = "s (m)"
	_probe_vel_chart.y_label = "m/s"
	_probe_vel_chart.set_data([
		{"name": "|V|", "points": p_s, "color": UiTheme.ACCENT},
		{"name": "u", "points": p_u, "color": Color("#2F6BD8")},
		{"name": "v", "points": p_v, "color": Color("#D9480F")},
	])

	_probe_aux_chart.title = "Line probe speed profile |V|(s)"
	_probe_aux_chart.x_label = "s (m)"
	_probe_aux_chart.y_label = "m/s"
	_probe_aux_chart.set_data([
		{"name": "|V|(s)", "points": p_s, "color": Color("#2F6BD8")},
	])
