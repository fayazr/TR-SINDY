class_name MlPage
extends Control
## Machine Learning Surrogates page:
## Supports all 9 TR-SINDy ML models (PINN, AE-SINDy, FNO-2D, DeepONet, ConvLSTM,
## Flow VAE, Ensemble Uncertainty, Flow GAN, Granger/Causal SINDy) with dynamic
## per-model parameter controls, graceful PyTorch availability status, native
## loss LineChart, comparison field plot, and model export.

signal run_ml_requested(model_key: String, params: Dictionary)
signal export_ml_requested()

var _layout: BoxContainer
var _left_card: PanelContainer
var _model_opt: OptionButton
var _torch_badge: PanelContainer
var _desc_lbl: Label
var _param_box: VBoxContainer
var _run_btn: Button
var _export_btn: Button

var _kpi_grid: GridContainer
var _kpi_m1: Dictionary
var _kpi_m2: Dictionary
var _kpi_m3: Dictionary
var _loss_chart: LineChart
var _plot_img: TextureRect
var _log_view: RichTextLabel

var _specs: Array = []
var _param_widgets: Dictionary = {}
var _torch_ok := false
var _has_flow := false
var _busy := false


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
	_left_card.custom_minimum_size = Vector2(350, 0)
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
	var title_l := UiKit.section_title("ML surrogates")
	title_l.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	head.add_child(title_l)
	_torch_badge = UiKit.make_pill_badge("Checking PyTorch…", "idle")
	head.add_child(_torch_badge)
	lv.add_child(head)

	_model_opt = OptionButton.new()
	_model_opt.fit_to_longest_item = false
	_model_opt.clip_text = true
	_model_opt.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	_model_opt.item_selected.connect(_on_model_selected)
	lv.add_child(UiKit.form_row("Model", _model_opt))

	_desc_lbl = UiKit.caption_label("Select a model to configure hyperparameters.")
	_desc_lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	lv.add_child(_desc_lbl)

	lv.add_child(HSeparator.new())
	lv.add_child(UiKit.section_title("Hyperparameters"))

	_param_box = VBoxContainer.new()
	_param_box.add_theme_constant_override("separation", 10)
	lv.add_child(_param_box)

	lv.add_child(HSeparator.new())

	_run_btn = Button.new()
	_run_btn.text = "Train / evaluate model"
	_run_btn.theme_type_variation = "PrimaryButton"
	_run_btn.disabled = true
	_run_btn.pressed.connect(_on_run_pressed)
	lv.add_child(_run_btn)

	_export_btn = Button.new()
	_export_btn.text = "Export trained model (.pt / .onnx)…"
	_export_btn.disabled = true
	_export_btn.pressed.connect(func() -> void: export_ml_requested.emit())
	lv.add_child(_export_btn)

	# --- Right results area ---
	var rscroll := ScrollContainer.new()
	rscroll.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	rscroll.size_flags_vertical = Control.SIZE_EXPAND_FILL
	rscroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	_layout.add_child(rscroll)

	var rv := VBoxContainer.new()
	rv.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	rv.add_theme_constant_override("separation", 12)
	rscroll.add_child(rv)

	var kpi_card := UiKit.make_card(18, 14)
	rv.add_child(kpi_card)
	_kpi_grid = GridContainer.new()
	_kpi_grid.columns = 3
	_kpi_grid.add_theme_constant_override("h_separation", 10)
	_kpi_grid.add_theme_constant_override("v_separation", 10)
	kpi_card.add_child(_kpi_grid)
	_kpi_m1 = UiKit.make_kpi("Primary metric", "—", "run a model")
	_kpi_m2 = UiKit.make_kpi("Secondary metric", "—", "")
	_kpi_m3 = UiKit.make_kpi("Active model", "—", "idle")
	_kpi_grid.add_child(_kpi_m1["panel"])
	_kpi_grid.add_child(_kpi_m2["panel"])
	_kpi_grid.add_child(_kpi_m3["panel"])

	var viz_card := UiKit.make_card(18, 16)
	viz_card.custom_minimum_size = Vector2(0, 320)
	rv.add_child(viz_card)
	var vv := VBoxContainer.new()
	vv.add_theme_constant_override("separation", 10)
	viz_card.add_child(vv)
	vv.add_child(UiKit.section_title("Predicted vs optical-flow field"))
	var plot_inset := UiKit.make_inset(14, 8)
	plot_inset.custom_minimum_size = Vector2(0, 240)
	plot_inset.size_flags_vertical = Control.SIZE_EXPAND_FILL
	vv.add_child(plot_inset)
	_plot_img = TextureRect.new()
	_plot_img.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	_plot_img.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	_plot_img.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_plot_img.size_flags_vertical = Control.SIZE_EXPAND_FILL
	plot_inset.add_child(_plot_img)

	var chart_card := UiKit.make_card(18, 16)
	chart_card.custom_minimum_size = Vector2(0, 230)
	rv.add_child(chart_card)
	_loss_chart = LineChart.new()
	_loss_chart.title = "Training loss curve"
	_loss_chart.x_label = "step"
	_loss_chart.y_label = "loss"
	_loss_chart.empty_text = "Train a neural surrogate to plot loss convergence"
	_loss_chart.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_loss_chart.size_flags_vertical = Control.SIZE_EXPAND_FILL
	chart_card.add_child(_loss_chart)

	var log_card := UiKit.make_card(18, 16)
	log_card.custom_minimum_size = Vector2(0, 150)
	rv.add_child(log_card)
	var lv2 := VBoxContainer.new()
	lv2.add_theme_constant_override("separation", 6)
	log_card.add_child(lv2)
	lv2.add_child(UiKit.section_title("ML log & causal summary"))
	_log_view = RichTextLabel.new()
	_log_view.selection_enabled = true
	_log_view.custom_minimum_size = Vector2(0, 96)
	_log_view.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_log_view.add_theme_font_override("normal_font", UiTheme.mono_font())
	_log_view.add_theme_font_size_override("normal_font_size", 12)
	_log_view.add_theme_color_override("default_color", UiTheme.TEXT_2)
	_log_view.text = "Ready. Select any neural surrogate or statistical model to train and evaluate."
	lv2.add_child(_log_view)


func set_mobile(is_mobile: bool) -> void:
	_layout.vertical = is_mobile
	_left_card.custom_minimum_size = Vector2(0, 0) if is_mobile else Vector2(350, 0)
	_kpi_grid.columns = 2 if is_mobile else 3
	MobileUi.phone_flow(self, _layout, is_mobile and MobileUi.is_phone())
	# Phone: keep model selector & Train button at the top until a model is evaluated.
	if not (is_mobile and MobileUi.is_phone()):
		_layout.move_child(_left_card, 0)


func set_flow_available(ok: bool) -> void:
	_has_flow = ok
	if not ok:
		_export_btn.disabled = true
	_update_run_state()


func set_busy(busy: bool) -> void:
	_busy = busy
	_update_run_state()


func load_specs(res: Dictionary) -> void:
	_torch_ok = bool(res.get("torch_available", false))
	var gpu_ok := bool(res.get("gpu_available", false))
	var android_no_torch := OS.has_feature("android") and not _torch_ok
	if _torch_ok:
		UiKit.set_badge_state(_torch_badge, "CUDA GPU" if gpu_ok else "PyTorch CPU", "done")
	elif android_no_torch:
		UiKit.set_badge_state(_torch_badge, "On-device ML", "done")
	else:
		UiKit.set_badge_state(_torch_badge, "NumPy / sklearn", "done")
	if android_no_torch and _export_btn != null:
		_export_btn.visible = false

	var raw_specs: Array = res.get("models", [])
	_specs = []
	for sp in raw_specs:
		if android_no_torch and bool(sp.get("requires_torch", false)):
			continue
		_specs.append(sp)
	_model_opt.clear()
	for sp in _specs:
		var suffix := ""
		if bool(sp.get("requires_torch", false)) and not _torch_ok:
			suffix = " (needs PyTorch)"
		_model_opt.add_item(str(sp.get("name", "")) + suffix)
	if not _specs.is_empty():
		# Default to POD-Ridge surrogate if torch isn't installed so user can train immediately
		var def_idx := 0
		if not _torch_ok:
			for i in _specs.size():
				if str(_specs[i].get("key", "")) == "pod_ridge":
					def_idx = i
					break
		_model_opt.select(def_idx)
		_on_model_selected(def_idx)


func _on_model_selected(idx: int) -> void:
	if idx < 0 or idx >= _specs.size():
		return
	var sp: Dictionary = _specs[idx]
	_desc_lbl.text = str(sp.get("description", ""))
	for c in _param_box.get_children():
		c.queue_free()
	_param_widgets.clear()

	var pdict: Dictionary = sp.get("params", {})
	for k in pdict.keys():
		var val: Variant = pdict[k]
		var spin := SpinBox.new()
		if str(k) == "nu":
			# Kinematic viscosity in m²/s (air 1.5e-5, water 1.0e-6): needs a fine step.
			spin.min_value = 0.0000001
			spin.max_value = 1.0
			spin.step = 0.0000001
			spin.suffix = "m²/s"
		elif val is float and (absf(val) < 1.0 or str(k) in ["lr", "threshold", "beta", "lambda_data", "lambda_pde"]):
			spin.min_value = 0.00001
			spin.max_value = 100.0
			spin.step = 0.0005 if absf(val) < 0.01 else 0.01
		else:
			spin.min_value = 1
			spin.max_value = 50000
			spin.step = 1
		spin.value = float(val)
		_param_widgets[str(k)] = spin
		_param_box.add_child(UiKit.form_row(str(k).capitalize(), spin))
	_update_run_state()


func _update_run_state() -> void:
	if _busy or not _has_flow or _specs.is_empty():
		_run_btn.disabled = true
		return
	var sp: Dictionary = _specs[clampi(_model_opt.selected, 0, _specs.size() - 1)]
	var needs_t := bool(sp.get("requires_torch", false))
	_run_btn.disabled = needs_t and not _torch_ok


func _on_run_pressed() -> void:
	if _specs.is_empty():
		return
	var sp: Dictionary = _specs[clampi(_model_opt.selected, 0, _specs.size() - 1)]
	var params := {}
	for k in _param_widgets.keys():
		var w: SpinBox = _param_widgets[k]
		params[k] = w.value
	_log_view.text = "Running %s…" % str(sp.get("name", ""))
	run_ml_requested.emit(str(sp.get("key", "")), params)


func append_log(msg: String) -> void:
	_log_view.text += "\n" + msg


func on_ml_result(res: Dictionary) -> void:
	var key := str(res.get("model_key", ""))
	var metrics: Dictionary = res.get("metrics", {})
	UiKit.set_kpi_value(_kpi_m3, key.to_upper(), "", "completed")
	var mkeys := metrics.keys()
	if mkeys.size() >= 1:
		(_kpi_m1["title"] as Label).text = str(mkeys[0]).replace("_", " ")
		var v1: Variant = metrics[mkeys[0]]
		UiKit.set_kpi_value(_kpi_m1, "%.4f" % float(v1) if v1 != null else "—", "", "metric 1")
	if mkeys.size() >= 2:
		(_kpi_m2["title"] as Label).text = str(mkeys[1]).replace("_", " ")
		var v2: Variant = metrics[mkeys[1]]
		UiKit.set_kpi_value(_kpi_m2, "%.4f" % float(v2) if v2 != null else "—", "", "metric 2")

	var png := str(res.get("plot_png", ""))
	if png != "":
		_plot_img.texture = UiKit.load_texture_from_png(png)
	else:
		_plot_img.texture = null

	var losses: Array = res.get("loss_history", [])
	if not losses.is_empty():
		var pts := PackedVector2Array()
		for i in losses.size():
			pts.append(Vector2(float(i + 1), float(losses[i])))
		_loss_chart.set_data([{"name": "Loss", "points": pts, "color": UiTheme.ACCENT}])
	else:
		_loss_chart.clear()

	_log_view.text = str(res.get("summary", "Complete."))
	if res.has("causal_terms") and res["causal_terms"] is Dictionary:
		var ct: Dictionary = res["causal_terms"]
		for out_k in ct.keys():
			_log_view.text += "\n%s ← %s" % [str(out_k), str(ct[out_k])]

	_export_btn.disabled = (key in ["causal", "ensemble", "pod_ridge", "mlp_surrogate", "rf_sensor"])
	if _layout.vertical and MobileUi.is_phone():
		_layout.move_child(_left_card, -1)
		var outer: ScrollContainer = get_node_or_null("PhoneScroll")
		if outer != null:
			outer.scroll_vertical = 0
