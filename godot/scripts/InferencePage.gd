class_name InferencePage
extends Control
## Trained Surrogate Inference page:
## Load any exported TR-SINDy .pt checkpoint (or use the last trained model from
## the ML Models tab) and run flow-field inference on the active video or
## standalone (for coordinate/generative models like PINN and Flow GAN).

signal load_model_requested()
signal use_last_model_requested()
signal run_inference_requested(params: Dictionary)
signal export_field_requested()

var _layout: BoxContainer
var _left_card: PanelContainer
var _load_btn: Button
var _use_last_btn: Button
var _run_btn: Button
var _play_btn: Button
var _export_btn: Button
var _model_badge: PanelContainer
var _model_info_lbl: Label
var _frame_sl: Dictionary
var _time_sl: Dictionary
var _steps_spin: SpinBox

var _kpi_grid: GridContainer
var _kpi_model: Dictionary
var _kpi_mean: Dictionary
var _kpi_max: Dictionary
var _kpi_rmse: Dictionary
var _plot_img: TextureRect
var _legend: ColorLegend
var _log_view: RichTextLabel

var _has_model := false
var _requires_flow := true
var _has_flow := false
var _has_last_trained := false
var _has_result := false
var _model_key := ""
var _n_frames := 1
var _busy := false
var _playing := false
var _play_accum := 0.0
var _infer_in_flight := false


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

	# --- Left controls card ---
	_left_card = UiKit.make_card(18, 0)
	_left_card.custom_minimum_size = Vector2(340, 0)
	_left_card.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_layout.add_child(_left_card)

	var scroll := ScrollContainer.new()
	scroll.set_anchors_preset(Control.PRESET_FULL_RECT)
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	_left_card.add_child(scroll)

	var m := MarginContainer.new()
	m.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	for s in ["margin_left", "margin_right", "margin_top", "margin_bottom"]:
		m.add_theme_constant_override(s, 16)
	scroll.add_child(m)

	var lv := VBoxContainer.new()
	lv.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	lv.add_theme_constant_override("separation", 12)
	m.add_child(lv)

	var head := HBoxContainer.new()
	var title_l := UiKit.section_title("Surrogate inference")
	title_l.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	head.add_child(title_l)
	_model_badge = UiKit.make_pill_badge("No model", "idle")
	head.add_child(_model_badge)
	lv.add_child(head)

	_load_btn = Button.new()
	_load_btn.text = "Load trained model (.pt)…"
	_load_btn.pressed.connect(func() -> void: load_model_requested.emit())
	lv.add_child(_load_btn)

	_use_last_btn = Button.new()
	_use_last_btn.text = "Use last trained model"
	_use_last_btn.disabled = true
	_use_last_btn.pressed.connect(func() -> void: use_last_model_requested.emit())
	lv.add_child(_use_last_btn)

	var info_inset := UiKit.make_inset(14, 12)
	lv.add_child(info_inset)
	_model_info_lbl = UiKit.caption_label("Load an exported .pt checkpoint or train a neural surrogate on the ML Models tab.")
	_model_info_lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	info_inset.add_child(_model_info_lbl)

	lv.add_child(HSeparator.new())
	lv.add_child(UiKit.section_title("Inference query"))

	_frame_sl = UiKit.slider_row("Input frame", 1.0, 1.0, 1.0, 1.0, "%.0f")
	lv.add_child(_frame_sl["box"])

	_time_sl = UiKit.slider_row("Standalone time t", 0.0, 1.0, 0.05, 0.5, "%.2f")
	lv.add_child(_time_sl["box"])

	_steps_spin = SpinBox.new()
	_steps_spin.min_value = 1
	_steps_spin.max_value = 30
	_steps_spin.value = 1
	lv.add_child(UiKit.form_row("Forecast steps", _steps_spin))

	lv.add_child(HSeparator.new())

	var action_row := HBoxContainer.new()
	action_row.add_theme_constant_override("separation", 8)
	_run_btn = Button.new()
	_run_btn.text = "Run inference"
	_run_btn.theme_type_variation = "PrimaryButton"
	_run_btn.disabled = true
	_run_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_run_btn.pressed.connect(_on_run_pressed)
	action_row.add_child(_run_btn)

	_play_btn = Button.new()
	_play_btn.text = "Play rollout"
	_play_btn.disabled = true
	_play_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_play_btn.pressed.connect(_toggle_play)
	action_row.add_child(_play_btn)
	lv.add_child(action_row)

	_export_btn = Button.new()
	_export_btn.text = "Export inferred field (.npz / .csv / .png)…"
	_export_btn.disabled = true
	_export_btn.pressed.connect(func() -> void: export_field_requested.emit())
	lv.add_child(_export_btn)

	visibility_changed.connect(func() -> void:
		if not visible and _playing:
			stop_playback()
	)

	# --- Right results area ---
	var rscroll := ScrollContainer.new()
	rscroll.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	rscroll.size_flags_vertical = Control.SIZE_EXPAND_FILL
	rscroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	_layout.add_child(rscroll)

	var rv := VBoxContainer.new()
	rv.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	rv.size_flags_vertical = Control.SIZE_EXPAND_FILL
	rv.add_theme_constant_override("separation", 12)
	rscroll.add_child(rv)

	# KPI strip
	var kpi_card := UiKit.make_card(18, 14)
	rv.add_child(kpi_card)
	_kpi_grid = GridContainer.new()
	_kpi_grid.columns = 4
	_kpi_grid.add_theme_constant_override("h_separation", 10)
	_kpi_grid.add_theme_constant_override("v_separation", 10)
	kpi_card.add_child(_kpi_grid)

	_kpi_model = UiKit.make_kpi("Surrogate", "—", "no model")
	_kpi_mean = UiKit.make_kpi("Predicted |V|", "—", "mean speed")
	_kpi_max = UiKit.make_kpi("Peak |V|", "—", "max speed")
	_kpi_rmse = UiKit.make_kpi("Inference RMSE", "—", "vs optical flow")
	_kpi_grid.add_child(_kpi_model["panel"])
	_kpi_grid.add_child(_kpi_mean["panel"])
	_kpi_grid.add_child(_kpi_max["panel"])
	_kpi_grid.add_child(_kpi_rmse["panel"])

	# Large visualization stage
	var viz_card := UiKit.make_card(18, 14)
	viz_card.size_flags_vertical = Control.SIZE_EXPAND_FILL
	viz_card.custom_minimum_size = Vector2(0, 460)
	rv.add_child(viz_card)

	var vv := VBoxContainer.new()
	vv.add_theme_constant_override("separation", 8)
	viz_card.add_child(vv)
	vv.add_child(UiKit.section_title("Predicted velocity field"))

	var plot_inset := UiKit.make_inset(14, 6)
	plot_inset.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	plot_inset.size_flags_vertical = Control.SIZE_EXPAND_FILL
	plot_inset.custom_minimum_size = Vector2(0, 380)
	vv.add_child(plot_inset)

	_plot_img = TextureRect.new()
	_plot_img.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	_plot_img.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	_plot_img.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_plot_img.size_flags_vertical = Control.SIZE_EXPAND_FILL
	plot_inset.add_child(_plot_img)

	_legend = ColorLegend.new()
	_legend.visible = false
	vv.add_child(_legend)

	# Inference log card
	var log_card := UiKit.make_card(18, 14)
	log_card.custom_minimum_size = Vector2(0, 120)
	rv.add_child(log_card)
	var lv2 := VBoxContainer.new()
	lv2.add_theme_constant_override("separation", 6)
	log_card.add_child(lv2)
	lv2.add_child(UiKit.section_title("Inference summary"))
	_log_view = RichTextLabel.new()
	_log_view.selection_enabled = true
	_log_view.custom_minimum_size = Vector2(0, 72)
	_log_view.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_log_view.add_theme_font_override("normal_font", UiTheme.mono_font())
	_log_view.add_theme_font_size_override("normal_font_size", 12)
	_log_view.add_theme_color_override("default_color", UiTheme.TEXT_2)
	_log_view.text = "Ready. Load a saved .pt surrogate (PINN and Flow GAN can run standalone; FNO, DeepONet, ConvLSTM, VAE, and AE-SINDy evaluate on the active optical-flow field)."
	lv2.add_child(_log_view)


func set_mobile(is_mobile: bool) -> void:
	_layout.vertical = is_mobile
	_left_card.custom_minimum_size = Vector2(0, 0) if is_mobile else Vector2(340, 0)
	_kpi_grid.columns = 2 if is_mobile else 4
	MobileUi.phone_flow(self, _layout, is_mobile and MobileUi.is_phone())
	# Phone: results lead, the controls follow underneath.
	_layout.move_child(_left_card, -1 if (is_mobile and MobileUi.is_phone()) else 0)


func set_flow_available(n_frames: int) -> void:
	_has_flow = n_frames > 0
	_n_frames = maxi(n_frames, 1)
	var sl: HSlider = _frame_sl["slider"]
	sl.min_value = 1.0
	sl.max_value = float(_n_frames)
	sl.value = clampf(sl.value, 1.0, float(_n_frames))
	if not _has_flow and _requires_flow and _playing:
		stop_playback()
	_update_buttons()


func set_last_trained_available(ok: bool) -> void:
	_has_last_trained = ok
	_update_buttons()


func set_busy(busy: bool) -> void:
	_busy = busy
	if busy and not _infer_in_flight and _playing:
		stop_playback()
	_update_buttons()


func stop_playback() -> void:
	_playing = false
	_play_accum = 0.0
	if _play_btn != null:
		_play_btn.text = "Play rollout"
	_update_buttons()


func on_inference_error() -> void:
	_infer_in_flight = false
	stop_playback()


func _update_buttons() -> void:
	_load_btn.disabled = _busy or _playing
	_use_last_btn.disabled = _busy or _playing or not _has_last_trained
	var can_run := _has_model and (not _requires_flow or _has_flow)
	_run_btn.disabled = _busy or _playing or not can_run
	_play_btn.disabled = (not _playing) and (_busy or not can_run)
	_export_btn.disabled = _busy or _playing or not _has_result


func on_model_loaded(info: Dictionary) -> void:
	stop_playback()
	_has_model = true
	_has_result = false
	_requires_flow = bool(info.get("requires_flow", true))
	_model_key = str(info.get("model_key", "")).to_lower()
	var cls_name := str(info.get("model_class", "Surrogate"))
	var mkey := _model_key.to_upper()
	var fname := str(info.get("filename", ""))
	var gs: Variant = info.get("grid_shape", null)
	var gtxt := ""
	if gs is Array and gs.size() == 2:
		gtxt = " · grid %d×%d" % [int(gs[1]), int(gs[0])]
	var mode_txt := "Standalone or video-backed" if not _requires_flow else "Requires optical flow"
	UiKit.set_badge_state(_model_badge, mkey if mkey != "" else cls_name, "done")
	_model_info_lbl.text = "%s (%s)%s\n%s" % [cls_name, fname, gtxt, mode_txt]
	UiKit.set_kpi_value(_kpi_model, mkey if mkey != "" else cls_name, "", fname)
	_log_view.text = "Loaded %s from %s. Ready to run inference." % [cls_name, fname]
	_update_buttons()


func _toggle_play() -> void:
	if _playing:
		stop_playback()
		return
	var can_run := _has_model and (not _requires_flow or _has_flow)
	if not can_run or _busy:
		return
	_playing = true
	_play_accum = 0.0
	_play_btn.text = "Pause rollout"
	_update_buttons()
	if not _infer_in_flight:
		_on_run_pressed()


func _process(delta: float) -> void:
	if not _playing or not visible or _infer_in_flight or _busy or not _has_model:
		return
	_play_accum += delta
	if _play_accum < 0.25:
		return
	_play_accum = 0.0
	if _has_flow and _n_frames > 1:
		var sl: HSlider = _frame_sl["slider"]
		var nxt := int(sl.value) + 1
		if nxt > _n_frames:
			nxt = 1
		sl.value = float(nxt)
	elif not _has_flow and _model_key != "gan":
		var sl_t: HSlider = _time_sl["slider"]
		var nxt_t := snappedf(sl_t.value + 0.05, 0.05)
		if nxt_t > 1.0001:
			nxt_t = 0.0
		sl_t.value = nxt_t
	_on_run_pressed()


func _on_run_pressed() -> void:
	if _infer_in_flight or not _has_model:
		return
	var fidx := maxi(0, int((_frame_sl["slider"] as HSlider).value) - 1)
	var tfrac := float((_time_sl["slider"] as HSlider).value)
	var steps := int(_steps_spin.value)
	_infer_in_flight = true
	if not _playing:
		_log_view.text = "Running inference…"
	run_inference_requested.emit({
		"frame_idx": fidx,
		"time_frac": tfrac,
		"n_steps": steps,
	})


func on_inference_result(res: Dictionary) -> void:
	_infer_in_flight = false
	_has_result = true
	var mean_v := float(res.get("mean_speed", 0.0))
	var max_v := float(res.get("max_speed", 0.0))
	var rmse_v: Variant = res.get("rmse", null)
	var mae_v: Variant = res.get("mae", null)
	var gs: Array = res.get("grid_shape", [])
	var gnote := ("%d×%d grid" % [int(gs[1]), int(gs[0])]) if gs.size() == 2 else "predicted"
	UiKit.set_kpi_value(_kpi_mean, "%.4f" % mean_v, "m/s", gnote)
	UiKit.set_kpi_value(_kpi_max, "%.4f" % max_v, "m/s", "peak speed")
	if rmse_v != null:
		UiKit.set_kpi_value(_kpi_rmse, "%.4f" % float(rmse_v), "m/s", "MAE %.4f" % float(mae_v if mae_v != null else 0.0))
	else:
		UiKit.set_kpi_value(_kpi_rmse, "—", "", "standalone mode")

	var png := str(res.get("plot_png", ""))
	if png != "":
		_plot_img.texture = UiKit.load_texture_from_png(png)
	else:
		_plot_img.texture = null

	var lg: Variant = res.get("legend", null)
	if lg is Dictionary and not lg.is_empty():
		_legend.visible = true
		_legend.setup(
			str(lg.get("title", "Predicted |V|")),
			str(lg.get("unit", "m/s")),
			float(lg.get("lo", 0.0)),
			float(lg.get("hi", 1.0)),
			int(lg.get("mode", 2)),
		)
	else:
		_legend.visible = false

	_log_view.text = str(res.get("summary", "Inference complete."))
	_update_buttons()
