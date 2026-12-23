class_name ReliabilityPage
extends Control
## Uncertainty quantification & out-of-distribution page.
## Runs a bootstrap ensemble of SINDy models with a conformal-calibrated 95%
## band, checks every frame's features against the training frames, and
## shows the four diagnostic plots rendered by the bridge.

signal run_requested(params: Dictionary)

var _members: SpinBox
var _train_slider: Dictionary
var _run_btn: Button
var _status_lbl: Label
var _summary_lbl: Label
var _kpi_grid: GridContainer
var _kpi_cov: Dictionary
var _kpi_band: Dictionary
var _kpi_terms: Dictionary
var _kpi_ood: Dictionary
var _imgs: Dictionary = {}
var _n_frames := 0
var _busy := false
var _scroll: ScrollContainer


func _init() -> void:
	set_anchors_preset(Control.PRESET_FULL_RECT)
	size_flags_horizontal = Control.SIZE_EXPAND_FILL
	size_flags_vertical = Control.SIZE_EXPAND_FILL
	_build_ui()


func _build_ui() -> void:
	var scroll := ScrollContainer.new()
	scroll.set_anchors_preset(Control.PRESET_FULL_RECT)
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	add_child(scroll)
	_scroll = scroll

	var root := VBoxContainer.new()
	root.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	root.add_theme_constant_override("separation", 12)
	scroll.add_child(root)

	# --- Controls card ---
	var card := UiKit.make_card(18, 18)
	root.add_child(card)
	var cv := VBoxContainer.new()
	cv.add_theme_constant_override("separation", 10)
	card.add_child(cv)
	var head := BoxContainer.new()
	head.vertical = MobileUi.is_phone()
	var t := UiKit.section_title("Uncertainty & out-of-distribution")
	t.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	head.add_child(t)
	_status_lbl = UiKit.caption_label("Run optical flow first.")
	head.add_child(_status_lbl)
	cv.add_child(head)
	var expl := UiKit.muted_label(
		"An ensemble of SINDy models is fitted on bootstrap resamples of whole frames from the training window. "
		+ "Their spread gives the uncertainty; a 95% band is calibrated on held-back frames and checked on the "
		+ "held-out test frames. Every pixel's features are also compared with the training frames, so frames "
		+ "the model has not seen anything like are flagged as out of distribution."
	)
	expl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	cv.add_child(expl)

	var row := HFlowContainer.new()
	row.add_theme_constant_override("h_separation", 16)
	row.add_theme_constant_override("v_separation", 8)
	cv.add_child(row)
	_members = SpinBox.new()
	_members.min_value = 3
	_members.max_value = 40
	_members.step = 1
	_members.value = 8
	_members.tooltip_text = "Ensemble members. More members give a steadier band but take longer (about 10 s each)."
	row.add_child(UiKit.form_row("Ensemble members", _members))
	_train_slider = UiKit.slider_row("Training frames", 30.0, 100.0, 5.0, 70.0, "%.0f%%")
	_train_slider["box"].custom_minimum_size = Vector2(320, 0)
	_train_slider["slider"].tooltip_text = "Share of frames used for fitting and calibration; the rest test coverage and OOD."
	row.add_child(_train_slider["box"])
	_run_btn = Button.new()
	_run_btn.text = "Run uncertainty & OOD"
	_run_btn.theme_type_variation = "PrimaryButton"
	_run_btn.disabled = true
	_run_btn.pressed.connect(_on_run)
	row.add_child(_run_btn)

	# --- KPIs ---
	_kpi_grid = GridContainer.new()
	_kpi_grid.columns = 4
	_kpi_grid.add_theme_constant_override("h_separation", 10)
	_kpi_grid.add_theme_constant_override("v_separation", 10)
	root.add_child(_kpi_grid)
	_kpi_cov = UiKit.make_kpi("Test coverage", "—", "target 95%")
	_kpi_band = UiKit.make_kpi("95% band", "—", "mean radius")
	_kpi_terms = UiKit.make_kpi("Robust terms", "—", "kept by ≥80% of members")
	_kpi_ood = UiKit.make_kpi("OOD frames", "—", "over 5% unfamiliar pixels")
	for k in [_kpi_cov, _kpi_band, _kpi_terms, _kpi_ood]:
		k["panel"].size_flags_horizontal = Control.SIZE_EXPAND_FILL
		_kpi_grid.add_child(k["panel"])

	_summary_lbl = UiKit.caption_label("")
	_summary_lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	root.add_child(_summary_lbl)

	# --- Plots ---
	for spec in [
		["timeline_png", "Prediction error against the calibrated 95% band", 300],
		["ood_png", "Out-of-distribution check per frame", 220],
		["coefficients_png", "SINDy term inclusion and coefficient intervals", 300],
		["maps_png", "Error, band and OOD maps for one frame", 250],
	]:
		var pc := UiKit.make_card(18, 14)
		root.add_child(pc)
		var pv := VBoxContainer.new()
		pv.add_theme_constant_override("separation", 8)
		pc.add_child(pv)
		pv.add_child(UiKit.section_title(spec[1]))
		var tex := TextureRect.new()
		tex.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
		tex.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
		tex.custom_minimum_size = Vector2(0, spec[2])
		tex.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		pv.add_child(tex)
		_imgs[spec[0]] = tex


func set_mobile(is_mobile: bool) -> void:
	_kpi_grid.columns = 2 if is_mobile else 4
	_train_slider["box"].custom_minimum_size = Vector2(0, 0) if is_mobile else Vector2(320, 0)
	_train_slider["box"].size_flags_horizontal = Control.SIZE_EXPAND_FILL if is_mobile else Control.SIZE_FILL


func set_flow_available(n_frames: int) -> void:
	_n_frames = n_frames
	_update_state()


func set_busy(busy: bool) -> void:
	_busy = busy
	_update_state()


func clear_results() -> void:
	for k in _imgs:
		_imgs[k].texture = null
	for k in [_kpi_cov, _kpi_band, _kpi_terms, _kpi_ood]:
		UiKit.set_kpi_value(k, "—")
	_summary_lbl.text = ""


func _update_state() -> void:
	_run_btn.disabled = _busy or _n_frames < 6
	if _n_frames == 0:
		_status_lbl.text = "Run optical flow first."
	elif _n_frames < 6:
		_status_lbl.text = "Needs at least 6 flow frames."
	else:
		_status_lbl.text = "%d frames ready · uses the SINDy settings from Setup" % _n_frames


func _on_run() -> void:
	run_requested.emit({
		"n_models": int(_members.value),
		"train_fraction": float(_train_slider["slider"].value) / 100.0,
	})


func on_result(res: Dictionary) -> void:
	var cov: Dictionary = res.get("coverage", {})
	var tc: Variant = cov.get("test", null)
	if tc != null:
		UiKit.set_kpi_value(_kpi_cov, "%.0f%%" % (float(tc) * 100.0), "", "%d test frames · target 95%%" % (res.get("test_frames", []) as Array).size())
	else:
		UiKit.set_kpi_value(_kpi_cov, "%.0f%%" % (float(cov.get("calibration", 0.0)) * 100.0), "", "calibration frames (no test split)")
	var pf: Dictionary = res.get("per_frame", {})
	var bands: Array = pf.get("band", [])
	var mb := 0.0
	for i in range(1, bands.size()):
		mb += float(bands[i])
	mb /= maxf(1.0, float(bands.size() - 1))
	UiKit.set_kpi_value(_kpi_band, "±%.4f" % mb, "m/s", "mean 95% radius")
	UiKit.set_kpi_value(_kpi_terms, str(int(res.get("n_robust_terms", 0))), "", "of %d in the ensemble" % (res.get("coefficients", []) as Array).size())
	var ood: Dictionary = res.get("ood", {})
	var flagged: Array = ood.get("flagged_frames", [])
	UiKit.set_kpi_value(_kpi_ood, "%d / %d" % [flagged.size(), int(res.get("n_frames", 0))], "", "frames over 5% unfamiliar")
	_summary_lbl.text = str(res.get("summary", ""))
	for k in _imgs:
		var p := str(res.get(k, ""))
		_imgs[k].texture = UiKit.load_texture_from_png(p) if p != "" else null


## Tour helpers
func tour_run_button() -> Button:
	return _run_btn


func tour_set_members(n: int) -> void:
	_members.value = n


func tour_scroll_to(px: int) -> void:
	_scroll.scroll_vertical = px


func tour_scroll_pos() -> int:
	return _scroll.scroll_vertical
