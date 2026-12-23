class_name SetupPage
extends Control
## Setup & Pipeline page: Video / ROI / Calibration, Optical Flow config,
## SINDy config, live preview, KPI tiles, native speed/error LineChart,
## and discovered equations / cross-validation / model comparison tabs.

signal open_video_requested()
signal open_roi_requested()
signal run_optical_flow_requested(cfg: Dictionary)
signal run_sindy_requested(cfg: Dictionary)
signal run_prediction_requested(flip: bool, free_rollout: bool)
signal run_cv_requested(cfg: Dictionary, k: int)
signal run_compare_requested()
signal preset_selected(name: String)

var _layout: BoxContainer
var _left_card: PanelContainer
var _left_scroll: ScrollContainer
var _right_scroll: ScrollContainer
var _flow_section_lbl: Label
var _sindy_section_lbl: Label
var _right_col: VBoxContainer
var _bottom_row: BoxContainer
var _prev_card: PanelContainer
var _img_inset: PanelContainer
var _chart_card: PanelContainer
var _eq_card: PanelContainer
var _preview_on_top := false

# Left controls
var _video_lbl: Label
var _roi_lbl: Label
var _preset_opt: OptionButton
var _backend_opt: OptionButton
var _multiscale_chk: CheckBox
var _smooth_opt: OptionButton
var _gauss_chk: CheckBox
var _nlm_chk: CheckBox
var _quality_chk: CheckBox

var _method_opt: OptionButton
var _lib_opt: OptionButton
var _deg_spin: SpinBox
var _opt_opt: OptionButton
var _thresh_sl: Dictionary
var _divfree_chk: CheckBox
var _free_rollout_chk: CheckBox

var _btn_open: Button
var _btn_roi: Button
var _btn_flow: Button
var _btn_sindy: Button
var _btn_pred: Button
var _btn_cv: Button
var _btn_cmp: Button

var _has_video := false
var _has_flow := false
var _has_sindy := false
var _busy := false

# Right readouts
var _kpi_grid: GridContainer
var _kpi_frames: Dictionary
var _kpi_speed: Dictionary
var _kpi_terms: Dictionary
var _kpi_rmse: Dictionary

var _preview_img: TextureRect
var _preview_caption: Label
var _speed_chart: LineChart
var _tabs: TabContainer
var _eq_text: RichTextLabel
var _cv_text: RichTextLabel
var _cmp_text: RichTextLabel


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

	# --- Left control card (scrollable) ---
	_left_card = UiKit.make_card(18, 0)
	_left_card.custom_minimum_size = Vector2(330, 0)
	_left_card.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_layout.add_child(_left_card)

	_left_scroll = ScrollContainer.new()
	_left_scroll.set_anchors_preset(Control.PRESET_FULL_RECT)
	_left_scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	_left_card.add_child(_left_scroll)

	var left_margin := MarginContainer.new()
	left_margin.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	for side in ["margin_left", "margin_right", "margin_top", "margin_bottom"]:
		left_margin.add_theme_constant_override(side, 16)
	_left_scroll.add_child(left_margin)

	var lv := VBoxContainer.new()
	lv.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	lv.add_theme_constant_override("separation", 12)
	left_margin.add_child(lv)

	# 1. Source & ROI
	lv.add_child(UiKit.section_title("Video & calibration"))
	var vid_btns := HBoxContainer.new()
	vid_btns.add_theme_constant_override("separation", 8)
	_btn_open = Button.new()
	_btn_open.text = "Open video…"
	_btn_open.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_btn_open.pressed.connect(func() -> void: open_video_requested.emit())
	vid_btns.add_child(_btn_open)

	_btn_roi = Button.new()
	_btn_roi.text = "ROI & scale…"
	_btn_roi.disabled = true
	_btn_roi.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_btn_roi.pressed.connect(func() -> void: open_roi_requested.emit())
	vid_btns.add_child(_btn_roi)
	lv.add_child(vid_btns)

	_video_lbl = UiKit.caption_label("No video loaded")
	_video_lbl.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	lv.add_child(_video_lbl)

	_roi_lbl = UiKit.caption_label("ROI: full frame · 0.0010 m/px")
	lv.add_child(_roi_lbl)

	_preset_opt = OptionButton.new()
	_preset_opt.add_item("Preset: custom")
	_preset_opt.item_selected.connect(func(idx: int) -> void:
		if idx > 0:
			preset_selected.emit(_preset_opt.get_item_text(idx))
	)
	lv.add_child(UiKit.form_row("Preset", _preset_opt))

	lv.add_child(HSeparator.new())

	# 2. Optical Flow
	_flow_section_lbl = UiKit.section_title("1 · Optical flow")
	lv.add_child(_flow_section_lbl)
	_backend_opt = OptionButton.new()
	for b in ["farneback", "lucas_kanade", "tvl1", "raft", "pwcnet"]:
		_backend_opt.add_item(b)
	lv.add_child(UiKit.form_row("Backend", _backend_opt))

	_smooth_opt = OptionButton.new()
	for s in ["none", "ema", "moving"]:
		_smooth_opt.add_item(s)
	lv.add_child(UiKit.form_row("Smoothing", _smooth_opt))

	_multiscale_chk = CheckBox.new()
	_multiscale_chk.text = "Multi-scale pyramid (3 levels)"
	lv.add_child(_multiscale_chk)

	var denoise_row := HBoxContainer.new()
	denoise_row.add_theme_constant_override("separation", 10)
	_gauss_chk = CheckBox.new()
	_gauss_chk.text = "Gaussian"
	_nlm_chk = CheckBox.new()
	_nlm_chk.text = "NLM denoise"
	denoise_row.add_child(_gauss_chk)
	denoise_row.add_child(_nlm_chk)
	lv.add_child(denoise_row)

	_quality_chk = CheckBox.new()
	_quality_chk.text = "Forward-backward quality check"
	_quality_chk.button_pressed = true
	lv.add_child(_quality_chk)

	_btn_flow = Button.new()
	_btn_flow.text = "Run optical flow"
	_btn_flow.theme_type_variation = "PrimaryButton"
	_btn_flow.disabled = true
	_btn_flow.pressed.connect(func() -> void: run_optical_flow_requested.emit(get_flow_config()))
	lv.add_child(_btn_flow)

	lv.add_child(HSeparator.new())

	# 3. SINDy Discovery
	_sindy_section_lbl = UiKit.section_title("2 · SINDy discovery")
	lv.add_child(_sindy_section_lbl)
	_method_opt = OptionButton.new()
	for m in ["classical", "ensemble", "sindy_pi", "pde_find", "weak", "sindyc"]:
		_method_opt.add_item(m)
	lv.add_child(UiKit.form_row("Method", _method_opt))

	_lib_opt = OptionButton.new()
	for l in ["polynomial", "fourier", "combined", "custom", "trig"]:
		_lib_opt.add_item(l)
	lv.add_child(UiKit.form_row("Library", _lib_opt))

	_deg_spin = SpinBox.new()
	_deg_spin.min_value = 1
	_deg_spin.max_value = 5
	_deg_spin.value = 3
	lv.add_child(UiKit.form_row("Degree / freq", _deg_spin))

	_opt_opt = OptionButton.new()
	for o in ["stlsq", "sr3", "frols", "constrained_sr3"]:
		_opt_opt.add_item(o)
	lv.add_child(UiKit.form_row("Optimizer", _opt_opt))

	_thresh_sl = UiKit.slider_row("Sparsity threshold", 0.005, 0.50, 0.005, 0.07, "%.3f")
	lv.add_child(_thresh_sl["box"])

	_divfree_chk = CheckBox.new()
	_divfree_chk.text = "Divergence-free projection (∇·u = 0)"
	lv.add_child(_divfree_chk)

	_free_rollout_chk = CheckBox.new()
	_free_rollout_chk.text = "Free rollout from frame 1 (long-horizon)"
	lv.add_child(_free_rollout_chk)

	var sindy_btns := HBoxContainer.new()
	sindy_btns.add_theme_constant_override("separation", 8)
	_btn_sindy = Button.new()
	_btn_sindy.text = "Fit SINDy"
	_btn_sindy.theme_type_variation = "PrimaryButton"
	_btn_sindy.disabled = true
	_btn_sindy.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_btn_sindy.pressed.connect(func() -> void: run_sindy_requested.emit(get_sindy_config()))
	sindy_btns.add_child(_btn_sindy)

	_btn_pred = Button.new()
	_btn_pred.text = "Predict"
	_btn_pred.disabled = true
	_btn_pred.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_btn_pred.pressed.connect(func() -> void: run_prediction_requested.emit(false, _free_rollout_chk.button_pressed))
	sindy_btns.add_child(_btn_pred)
	lv.add_child(sindy_btns)

	var diag_btns := HBoxContainer.new()
	diag_btns.add_theme_constant_override("separation", 8)
	_btn_cv = Button.new()
	_btn_cv.text = "5-Fold CV"
	_btn_cv.disabled = true
	_btn_cv.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_btn_cv.pressed.connect(func() -> void: run_cv_requested.emit(get_sindy_config(), 5))
	diag_btns.add_child(_btn_cv)

	_btn_cmp = Button.new()
	_btn_cmp.text = "Compare"
	_btn_cmp.disabled = true
	_btn_cmp.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_btn_cmp.pressed.connect(func() -> void: run_compare_requested.emit())
	diag_btns.add_child(_btn_cmp)
	lv.add_child(diag_btns)

	# --- Right results area (scrollable) ---
	_right_scroll = ScrollContainer.new()
	_right_scroll.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_right_scroll.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_right_scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	_layout.add_child(_right_scroll)

	_right_col = VBoxContainer.new()
	_right_col.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_right_col.add_theme_constant_override("separation", 12)
	_right_scroll.add_child(_right_col)

	# KPI Card
	var kpi_card := UiKit.make_card(18, 14)
	_right_col.add_child(kpi_card)
	_kpi_grid = GridContainer.new()
	_kpi_grid.columns = 4
	_kpi_grid.add_theme_constant_override("h_separation", 10)
	_kpi_grid.add_theme_constant_override("v_separation", 10)
	kpi_card.add_child(_kpi_grid)

	_kpi_frames = UiKit.make_kpi("Frames", "—", "no video")
	_kpi_speed = UiKit.make_kpi("Mean |V|", "—", "optical flow")
	_kpi_terms = UiKit.make_kpi("SINDy terms", "—", "sparse ODE")
	_kpi_rmse = UiKit.make_kpi("Prediction RMSE", "—", "vs optical flow")
	_kpi_grid.add_child(_kpi_frames["panel"])
	_kpi_grid.add_child(_kpi_speed["panel"])
	_kpi_grid.add_child(_kpi_terms["panel"])
	_kpi_grid.add_child(_kpi_rmse["panel"])

	# Primary stage: Full-width large Video / Flow Preview card
	_prev_card = UiKit.make_card(18, 14)
	_prev_card.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_prev_card.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_prev_card.custom_minimum_size = Vector2(0, 440)
	_right_col.add_child(_prev_card)
	var pv := VBoxContainer.new()
	pv.add_theme_constant_override("separation", 8)
	_prev_card.add_child(pv)
	pv.add_child(UiKit.section_title("Live flow preview"))
	_img_inset = UiKit.make_inset(14, 6)
	_img_inset.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_img_inset.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_img_inset.custom_minimum_size = Vector2(0, 360)
	pv.add_child(_img_inset)
	_preview_img = TextureRect.new()
	_preview_img.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	_preview_img.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	_preview_img.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_preview_img.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_img_inset.add_child(_preview_img)
	_preview_caption = UiKit.caption_label("Open a video and run optical flow to inspect the velocity field.")
	pv.add_child(_preview_caption)

	# Bottom row: Native LineChart + Equations / CV / Model comparison tabs
	_bottom_row = BoxContainer.new()
	_bottom_row.vertical = false
	_bottom_row.add_theme_constant_override("separation", 12)
	_right_col.add_child(_bottom_row)

	_chart_card = UiKit.make_card(18, 16)
	_chart_card.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_chart_card.custom_minimum_size = Vector2(280, 260)
	_bottom_row.add_child(_chart_card)
	_speed_chart = LineChart.new()
	_speed_chart.title = "Flow speed & prediction error"
	_speed_chart.x_label = "frame"
	_speed_chart.y_label = "m/s"
	_speed_chart.empty_text = "Run optical flow to plot frame velocity statistics"
	_speed_chart.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_speed_chart.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_chart_card.add_child(_speed_chart)

	_eq_card = UiKit.make_card(18, 16)
	_eq_card.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_eq_card.custom_minimum_size = Vector2(280, 260)
	_bottom_row.add_child(_eq_card)
	_tabs = TabContainer.new()
	_tabs.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_tabs.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_eq_card.add_child(_tabs)

	_eq_text = _make_mono_view("Discovered equations will appear here after fitting SINDy.")
	_eq_text.name = "Equations"
	_tabs.add_child(_eq_text)

	_cv_text = _make_mono_view("Run 5-Fold Cross-Validation to measure fold RMSE and coefficient stability.")
	_cv_text.name = "Cross-Validation"
	_tabs.add_child(_cv_text)

	_cmp_text = _make_mono_view("Run Model Comparison to benchmark polynomial, Fourier, and SR3 libraries.")
	_cmp_text.name = "Model Comparison"
	_tabs.add_child(_cmp_text)


func _make_mono_view(placeholder: String) -> RichTextLabel:
	var r := RichTextLabel.new()
	r.selection_enabled = true
	r.fit_content = false
	r.custom_minimum_size = Vector2(0, 150)
	r.add_theme_font_override("normal_font", UiTheme.mono_font())
	r.add_theme_font_size_override("normal_font_size", 13)
	r.add_theme_color_override("default_color", UiTheme.TEXT)
	r.text = placeholder
	return r


func focus_section(section: String) -> void:
	var target: Control = null
	if section == "flow":
		target = _flow_section_lbl
	elif section == "sindy":
		target = _sindy_section_lbl
		if _tabs != null:
			_tabs.current_tab = 0
	if target == null:
		return
	var outer: ScrollContainer = get_node_or_null("PhoneScroll")
	if outer != null and outer.vertical_scroll_mode != ScrollContainer.SCROLL_MODE_DISABLED:
		var y_off := int(target.global_position.y - outer.global_position.y) + outer.scroll_vertical - 8
		outer.scroll_vertical = maxi(0, y_off)
	elif _left_scroll != null:
		_left_scroll.scroll_vertical = maxi(0, int(target.position.y) - 8)


func show_preview_top(on: bool) -> void:
	_preview_on_top = on
	_apply_phone_order()
	var outer: ScrollContainer = get_node_or_null("PhoneScroll")
	if outer != null:
		outer.scroll_vertical = 0


func _apply_phone_order() -> void:
	var phone_portrait := _layout.vertical and MobileUi.is_phone()
	if phone_portrait and _preview_on_top:
		_layout.move_child(_right_scroll, 0)
		_right_col.move_child(_prev_card, 0)
	else:
		_layout.move_child(_left_card, 0)
		_right_col.move_child(_prev_card, 1)


func set_mobile(is_mobile: bool) -> void:
	_layout.vertical = is_mobile
	_bottom_row.vertical = is_mobile
	_left_card.custom_minimum_size = Vector2(0, 260) if is_mobile else Vector2(330, 0)
	_prev_card.custom_minimum_size = Vector2(0, 290) if is_mobile else Vector2(0, 440)
	_img_inset.custom_minimum_size = Vector2(0, 220) if is_mobile else Vector2(0, 360)
	_chart_card.custom_minimum_size = Vector2(0, 240) if is_mobile else Vector2(280, 260)
	_eq_card.custom_minimum_size = Vector2(0, 220) if is_mobile else Vector2(280, 260)
	_kpi_grid.columns = 2 if is_mobile else 4
	MobileUi.phone_flow(self, _layout, is_mobile and MobileUi.is_phone())
	_apply_phone_order()


func set_backends(backends: Array) -> void:
	_backend_opt.clear()
	for b in backends:
		_backend_opt.add_item(str(b))


func set_presets(presets: Array) -> void:
	_preset_opt.clear()
	_preset_opt.add_item("Preset: custom")
	for p in presets:
		if p is Dictionary:
			_preset_opt.add_item(str(p.get("name", "")))
		else:
			_preset_opt.add_item(str(p))


func apply_preset_dict(p: Dictionary) -> void:
	var of: Dictionary = p.get("optical_flow", {})
	var sn: Dictionary = p.get("sindy", {})
	_select_option_text(_backend_opt, str(of.get("backend", "farneback")))
	_select_option_text(_smooth_opt, str(of.get("temporal_smoothing", "none")))
	_multiscale_chk.button_pressed = bool(of.get("multiscale", false))
	_select_option_text(_lib_opt, str(sn.get("library", "polynomial")))
	if sn.has("degree"):
		_deg_spin.value = int(sn["degree"])
	if sn.has("threshold"):
		(_thresh_sl["slider"] as HSlider).value = float(sn["threshold"])


func _select_option_text(opt: OptionButton, txt: String) -> void:
	for i in opt.item_count:
		if opt.get_item_text(i) == txt:
			opt.select(i)
			return


func get_flow_config() -> Dictionary:
	return {
		"backend": _backend_opt.get_item_text(_backend_opt.selected) if _backend_opt.selected >= 0 else "farneback",
		"multiscale": _multiscale_chk.button_pressed,
		"temporal_smoothing": _smooth_opt.get_item_text(_smooth_opt.selected) if _smooth_opt.selected >= 0 else "none",
		"enable_gauss": _gauss_chk.button_pressed,
		"enable_nlm": _nlm_chk.button_pressed,
		"compute_quality": _quality_chk.button_pressed,
	}


func get_sindy_config() -> Dictionary:
	return {
		"method": _method_opt.get_item_text(_method_opt.selected) if _method_opt.selected >= 0 else "classical",
		"library": _lib_opt.get_item_text(_lib_opt.selected) if _lib_opt.selected >= 0 else "polynomial",
		"degree": int(_deg_spin.value),
		"n_freq": int(_deg_spin.value),
		"optimizer": _opt_opt.get_item_text(_opt_opt.selected) if _opt_opt.selected >= 0 else "stlsq",
		"threshold": (_thresh_sl["slider"] as HSlider).value,
		"divergence_free": _divfree_chk.button_pressed,
	}


func is_free_rollout() -> bool:
	return _free_rollout_chk.button_pressed if _free_rollout_chk != null else false


func set_busy(busy: bool) -> void:
	_busy = busy
	_update_buttons()


func _update_buttons() -> void:
	_btn_open.disabled = _busy
	_btn_roi.disabled = _busy or not _has_video
	_btn_flow.disabled = _busy or not _has_video
	_btn_sindy.disabled = _busy or not _has_flow
	_btn_pred.disabled = _busy or not _has_sindy
	_btn_cv.disabled = _busy or not _has_flow
	_btn_cmp.disabled = _busy or not _has_flow


func on_video_loaded(info: Dictionary, mpp: float = 0.001) -> void:
	var w := int(info.get("width", 0))
	var h := int(info.get("height", 0))
	var fps := float(info.get("fps", 30.0))
	var fc := int(info.get("frame_count", 0))
	_video_lbl.text = "%s · %d×%d · %.1f fps" % [str(info.get("filename", "")), w, h, fps]
	_roi_lbl.text = "ROI: [0, 0, %d, %d] · %.5f m/px" % [w, h, mpp]
	UiKit.set_kpi_value(_kpi_frames, str(fc), "frames", "%d×%d @ %.0f fps" % [w, h, fps])
	UiKit.set_kpi_value(_kpi_speed, "—", "", "optical flow")
	UiKit.set_kpi_value(_kpi_terms, "—", "", "sparse ODE")
	UiKit.set_kpi_value(_kpi_rmse, "—", "", "vs optical flow")
	_speed_chart.clear()
	_eq_text.text = "Discovered equations will appear here after fitting SINDy."
	_cv_text.text = "Run 5-Fold Cross-Validation to measure fold RMSE and coefficient stability."
	_cmp_text.text = "Run Model Comparison to benchmark polynomial, Fourier, and SR3 libraries."
	_preview_img.texture = UiKit.load_texture_from_png(str(info.get("first_frame_png", "")))
	_preview_caption.text = "First video frame loaded. Adjust ROI & scale or run optical flow."
	_has_video = true
	_has_flow = false
	_has_sindy = false
	_update_buttons()


func on_project_loaded(state: Dictionary) -> void:
	var vinfo: Dictionary = state.get("video_info", {}) if state.get("video_info") is Dictionary else {}
	var vfile := str(state.get("video_file", ""))
	var mpp := float(state.get("meters_per_pixel", 0.001))
	var roi: Variant = state.get("roi_box", [])
	var nf := int(state.get("n_frames", 0))

	_has_video = not vinfo.is_empty()
	_has_flow = bool(state.get("has_flow", false)) and nf > 0
	_has_sindy = bool(state.get("has_sindy", false))

	if _has_video:
		var w := int(vinfo.get("width", 0))
		var h := int(vinfo.get("height", 0))
		var fps := float(vinfo.get("fps", 30.0))
		_video_lbl.text = "%s · %d×%d · %.1f fps" % [str(vinfo.get("filename", vfile.get_file())), w, h, fps]
		var png := str(vinfo.get("first_frame_png", ""))
		if png != "":
			_preview_img.texture = UiKit.load_texture_from_png(png)
			_preview_caption.text = "Project loaded. %s" % ("Optical flow ready." if _has_flow else "Run optical flow to continue.")
	elif vfile != "":
		_video_lbl.text = "%s (file not found on disk)" % vfile.get_file()
		_preview_img.texture = null
		_preview_caption.text = "Project loaded with bundled optical flow." if _has_flow else "Project video not found on disk."
	else:
		_video_lbl.text = "No video loaded"
		_preview_img.texture = null
		_preview_caption.text = "Open a video and run optical flow to inspect the velocity field."

	if roi is Array and roi.size() == 4:
		_roi_lbl.text = "ROI: [%d, %d, %d, %d] · %.5f m/px" % [int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]), mpp]
	else:
		_roi_lbl.text = "ROI: full frame · %.5f m/px" % mpp

	apply_preset_dict({
		"optical_flow": state.get("flow_cfg", {}),
		"sindy": state.get("sindy_cfg", {}),
	})
	var sn: Dictionary = state.get("sindy_cfg", {}) if state.get("sindy_cfg") is Dictionary else {}
	if sn.has("method"):
		_select_option_text(_method_opt, str(sn["method"]))
	if sn.has("optimizer"):
		_select_option_text(_opt_opt, str(sn["optimizer"]))
	if sn.has("divergence_free"):
		_divfree_chk.button_pressed = bool(sn["divergence_free"])

	if _has_flow:
		UiKit.set_kpi_value(_kpi_frames, str(nf), "frames", "loaded project")
	else:
		UiKit.set_kpi_value(_kpi_frames, "—", "", "no flow")
	UiKit.set_kpi_value(_kpi_speed, "—", "", "optical flow")
	UiKit.set_kpi_value(_kpi_terms, "—", "", "sparse ODE")
	UiKit.set_kpi_value(_kpi_rmse, "—", "", "vs optical flow")
	_speed_chart.clear()
	_eq_text.text = "Discovered equations will appear here after fitting SINDy."
	_cv_text.text = "Run 5-Fold Cross-Validation to measure fold RMSE and coefficient stability."
	_cmp_text.text = "Run Model Comparison to benchmark polynomial, Fourier, and SR3 libraries."
	_update_buttons()


func on_roi_updated(cal: Dictionary) -> void:
	var roi: Array = cal.get("roi_box", [])
	var mpp := float(cal.get("meters_per_pixel", 0.001))
	if roi.size() == 4:
		_roi_lbl.text = "ROI: [%d, %d, %d, %d] · %.5f m/px" % [int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]), mpp]
	var png := str(cal.get("preview_png", ""))
	if png != "":
		_preview_img.texture = UiKit.load_texture_from_png(png)
		_preview_caption.text = "Cropped ROI preview."


func on_preview_frame(png: String, frame_idx: int) -> void:
	var tex := UiKit.load_texture_from_png(png)
	if tex != null:
		_preview_img.texture = tex
		_preview_caption.text = "Optical flow preview · Frame %d" % (frame_idx + 1)


func on_optical_flow_done(res: Dictionary) -> void:
	var n := int(res.get("frames", 0))
	var mean_v := float(res.get("mean_speed", 0.0))
	var max_v := float(res.get("max_speed", 0.0))
	UiKit.set_kpi_value(_kpi_frames, str(n), "frames", "%d×%d (%s)" % [int(res.get("roi_w", 0)), int(res.get("roi_h", 0)), str(res.get("backend", ""))])
	UiKit.set_kpi_value(_kpi_speed, "%.3f" % mean_v, "m/s", "max %.3f m/s" % max_v)
	var png := str(res.get("preview_png", ""))
	if png != "":
		_preview_img.texture = UiKit.load_texture_from_png(png)
		_preview_caption.text = "Optical flow complete · %d frames (%s)" % [n, str(res.get("backend", ""))]
	var speeds: Array = res.get("speed_series", [])
	if not speeds.is_empty():
		var pts := PackedVector2Array()
		for i in speeds.size():
			pts.append(Vector2(float(i + 1), float(speeds[i])))
		_speed_chart.title = "Mean flow speed |V| per frame"
		_speed_chart.y_label = "m/s"
		_speed_chart.set_data([{"name": "Mean |V|", "points": pts, "color": UiTheme.ACCENT}])
	_has_flow = n > 0
	_has_sindy = false
	_update_buttons()


func on_sindy_done(res: Dictionary) -> void:
	var n_terms := int(res.get("n_terms", 0))
	UiKit.set_kpi_value(_kpi_terms, str(n_terms), "terms", "%s · %s" % [str(res.get("library", "")), str(res.get("optimizer", ""))])
	var eqs: Array = res.get("equations", [])
	var lines: Array[String] = []
	var lhs := ["du/dt", "dv/dt"]
	for i in eqs.size():
		var head: String = lhs[i] if i < lhs.size() else ("dx%d/dt" % i)
		lines.append("%s = %s" % [head, str(eqs[i])])
	_eq_text.text = "\n\n".join(lines) if not lines.is_empty() else "(Zero terms — lower sparsity threshold)"
	_tabs.current_tab = 0
	_has_sindy = true
	_update_buttons()


func on_prediction_done(res: Dictionary) -> void:
	var ov: Dictionary = res.get("overall", {})
	var rmse := float(ov.get("rmse", 0.0))
	var mae := float(ov.get("mae", 0.0))
	var is_free := bool(res.get("free_rollout", false))
	var diverged := bool(res.get("diverged", false))
	var sub := "MAE %.4f" % mae
	if is_free:
		sub += " · free rollout" + (" (clipped)" if diverged else "")
	UiKit.set_kpi_value(_kpi_rmse, "%.4f" % rmse, "m/s", sub)
	var pf_rmse: Array = res.get("per_frame_rmse", [])
	var pf_mae: Array = res.get("per_frame_mae", [])
	if not pf_rmse.is_empty():
		var p1 := PackedVector2Array()
		var p2 := PackedVector2Array()
		for i in pf_rmse.size():
			p1.append(Vector2(float(i + 1), float(pf_rmse[i])))
			if i < pf_mae.size():
				p2.append(Vector2(float(i + 1), float(pf_mae[i])))
		_speed_chart.title = "SINDy prediction error per frame"
		_speed_chart.y_label = "m/s"
		_speed_chart.set_data([
			{"name": "RMSE", "points": p1, "color": UiTheme.ACCENT},
			{"name": "MAE", "points": p2, "color": Color("#8A949F")},
		])


func on_cv_done(res: Dictionary) -> void:
	var rmses: Array = res.get("fold_rmses", [])
	var lines: Array[String] = [
		"K-Fold Cross-Validation (k = %d)" % int(res.get("k", rmses.size())),
		"Mean RMSE: %.5f ± %.5f" % [float(res.get("mean_rmse", 0.0)), float(res.get("std_rmse", 0.0))],
		"Coefficient std: %.5f" % float(res.get("coef_std", 0.0)),
		"",
	]
	for i in rmses.size():
		lines.append("  Fold %d:  RMSE = %.5f" % [i + 1, float(rmses[i])])
	_cv_text.text = "\n".join(lines)
	_tabs.current_tab = 1


func on_compare_done(res: Dictionary) -> void:
	var models: Array = res.get("models", [])
	var lines: Array[String] = ["Model                      Terms     RMSE", "----------------------------------------------"]
	for m in models:
		var nm := str(m.get("name", ""))
		var nt := int(m.get("n_terms", 0))
		var r_val: Variant = m.get("rmse", null)
		var r_str := "failed" if r_val == null else ("%.5f" % float(r_val))
		lines.append("%-26s %5d   %s" % [nm, nt, r_str])
	_cmp_text.text = "\n".join(lines)
	_tabs.current_tab = 2
