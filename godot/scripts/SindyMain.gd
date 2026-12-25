extends Control
## Root shell for Drishti Vision (Godot 4.7 · FieldForge daylight UI).
##
## Features:
## - Pale sky ground (#EEF2F5) with floating white cards and ink-black pills
## - Top bar: Drishti Vision mark, segmented page navigation (Setup, Visualization,
##   ML Models, Export), compact pipeline stepper (① Flow · ② SINDy · ③ Predict),
##   Settings / Help, and primary Run Pipeline pill
## - Adaptive desktop & mobile/Android layout (auto on narrow viewports or TR_MOBILE=1)
## - Dev capture hooks: TR_SHOT, TR_SHOT_FRAMES, TR_PAGE, TR_DEMO, TR_MOBILE

const PAGES := ["setup", "visualize", "reliability", "ml", "inference", "export"]
const PAGE_LABELS := ["Setup", "Visualization", "Reliability", "ML Models", "Inference", "Export"]
## Phone-width labels: six full labels need ~560 px and would widen the layout past the screen.
const PAGE_LABELS_SHORT := ["Setup", "Viz", "UQ", "ML", "Infer", "Export"]

var _backend: Backend
var _splash: Splash
var _is_mobile := false

# Phone shell (Android, or TR_MOBILE=1): dp scaling, glass, bottom navigation
const PHONE_TABS := [["run", "Setup"], ["results", "Results"], ["check", "Reliability"], ["ml", "ML"], ["more", "More"]]
const PAGE_TO_TAB := [0, 1, 2, 3, 4, 4]
var _phone := false
var _phone_land := false
var _phone_nav: PanelContainer
var _phone_box: BoxContainer
var _phone_sheet: MobileUi.Sheet
var _phone_step_row: HBoxContainer

# Shell layout
var _outer_margin: MarginContainer
var _root_vb: VBoxContainer
var _top_card: PanelContainer
var _top_row1: HBoxContainer
var _top_row2: HBoxContainer
var _nav_btns: Array[Button] = []
var _step_flow: PanelContainer
var _step_sindy: PanelContainer
var _step_pred: PanelContainer
var _brand_title: Label
var _help_btn: Button
var _run_all_btn: Button

# Pages
var _page_host: Control
var _setup_page: SetupPage
var _viz_page: VisualizePage
var _rel_page: ReliabilityPage
var _ml_page: MlPage
var _infer_page: InferencePage
var _export_page: ExportPage
var _current_page := 0

# Bottom status bar
var _status_dot: ColorRect
var _status_lbl: Label
var _progress_bar: ProgressBar
var _cancel_btn: Button
var _backend_lbl: Label

# Dialogs
var _file_dialog: FileDialog
var _video_name := ""   # names the files suggested in save dialogs
var _file_cb: Callable
var _roi_dialog: RoiDialog
var _settings_dialog: SettingsDialog
var _help_dialog: AcceptDialog
var _error_dialog: AcceptDialog

# Cached state
var _video_info: Dictionary = {}
var _roi_box: Array = []
var _calib_px := 100.0
var _calib_m := 0.1
var _n_frames := 0
var _auto_chain := false

# Dev screenshot hook
var _shot_path := ""
var _shot_frames_left := -1
var _demo_video := ""
var _demo_started := false
var _demo_ready_for_shot := false
var _tour_mode := false
var _tour_cursor
var _tour_frame := 0
var _tour_last_done := ""


func _ready() -> void:
	_shot_path = OS.get_environment("TR_SHOT").strip_edges()
	var sf := OS.get_environment("TR_SHOT_FRAMES").strip_edges()
	if sf != "":
		_shot_frames_left = maxi(2, int(sf))
	elif _shot_path != "":
		_shot_frames_left = 12
	_demo_video = OS.get_environment("TR_DEMO").strip_edges()
	_tour_mode = OS.get_environment("TR_TOUR") == "1"
	_phone = MobileUi.is_phone()
	if _phone:
		MobileUi.apply_density(get_window())
		UiTheme.set_glass(true)
		get_tree().set_quit_on_go_back(false)
	_is_mobile = _phone or get_viewport_rect().size.x < 860.0

	theme = UiTheme.build(1.0, _is_mobile)
	if _phone:
		_build_phone_shell()
	else:
		_build_shell()
	_build_dialogs()
	_select_page(0)

	# Splash screen (skip delay when taking automated screenshots or tour recording)
	if _shot_path == "" and not _tour_mode:
		var layer := CanvasLayer.new()
		layer.layer = 10
		add_child(layer)
		_splash = Splash.new(1.0)
		layer.add_child(_splash)
		_splash.step(0.25, "Starting analysis engine")

	_backend = Backend.new()
	add_child(_backend)
	_backend.backend_ready.connect(_on_backend_ready)
	_backend.startup_progress.connect(_on_startup_progress)
	_backend.backend_error.connect(_on_backend_error)
	_backend.event_received.connect(_on_backend_event)
	_backend.start()

	# Apply initial requested page
	var req_page := OS.get_environment("TR_PAGE").strip_edges().to_lower()
	if req_page != "":
		var idx := PAGES.find(req_page)
		if idx >= 0:
			_select_page(idx)

	if _tour_mode:
		var cl := CanvasLayer.new()
		cl.layer = 100
		add_child(cl)
		var tc_script: GDScript = load("res://scripts/TourCursor.gd")
		_tour_cursor = tc_script.new()
		cl.add_child(_tour_cursor)

	get_viewport().size_changed.connect(_on_viewport_resized)
	_apply_responsive()
	if _phone and OS.get_environment("TR_SHEET") == "more":
		_on_phone_tab(4)


func _build_shell() -> void:
	var sky := ColorRect.new()
	sky.color = UiTheme.BG
	sky.set_anchors_preset(Control.PRESET_FULL_RECT)
	sky.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(sky)

	_outer_margin = MarginContainer.new()
	_outer_margin.set_anchors_preset(Control.PRESET_FULL_RECT)
	add_child(_outer_margin)

	_root_vb = VBoxContainer.new()
	_root_vb.add_theme_constant_override("separation", 12)
	_outer_margin.add_child(_root_vb)

	# --- Top bar card ---
	_top_card = UiKit.make_card(18, 12)
	_root_vb.add_child(_top_card)

	var top_vb := VBoxContainer.new()
	top_vb.add_theme_constant_override("separation", 8)
	_top_card.add_child(top_vb)

	_top_row1 = HBoxContainer.new()
	_top_row1.add_theme_constant_override("separation", 12)
	top_vb.add_child(_top_row1)

	# Brand mark + wordmark
	var brand_hb := HBoxContainer.new()
	brand_hb.add_theme_constant_override("separation", 8)
	var mark := TextureRect.new()
	if ResourceLoader.exists("res://icon.png"):
		mark.texture = load("res://icon.png")
	mark.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	mark.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	mark.custom_minimum_size = Vector2(28, 28)
	brand_hb.add_child(mark)

	_brand_title = Label.new()
	_brand_title.text = "Drishti"
	_brand_title.theme_type_variation = "Heading"
	brand_hb.add_child(_brand_title)

	var b2 := Label.new()
	b2.text = "Vision"
	b2.add_theme_font_override("font", UiTheme.make_font(400))
	b2.add_theme_font_size_override("font_size", 18)
	b2.add_theme_color_override("font_color", UiTheme.TEXT_3)
	brand_hb.add_child(b2)
	_top_row1.add_child(brand_hb)

	# Segmented nav container (moves to row 2 on mobile)
	var nav_track := PanelContainer.new()
	nav_track.add_theme_stylebox_override("panel", UiTheme.box(UiTheme.ELEVATED, 16, Color(0, 0, 0, 0), 0, 3))
	nav_track.name = "NavTrack"
	var nav_hb := HBoxContainer.new()
	nav_hb.add_theme_constant_override("separation", 2)
	nav_track.add_child(nav_hb)
	for i in PAGE_LABELS.size():
		var nb := Button.new()
		nb.text = PAGE_LABELS[i]
		nb.theme_type_variation = "GhostButton"
		nb.toggle_mode = true
		var idx := i
		nb.pressed.connect(func() -> void: _select_page(idx))
		nav_hb.add_child(nb)
		_nav_btns.append(nb)
	_top_row1.add_child(nav_track)

	# Pipeline stepper pills (clickable navigation shortcuts)
	var step_hb := HBoxContainer.new()
	step_hb.name = "Stepper"
	step_hb.add_theme_constant_override("separation", 6)
	_step_flow = UiKit.make_pill_badge("① Flow", "idle")
	_step_sindy = UiKit.make_pill_badge("② SINDy", "idle")
	_step_pred = UiKit.make_pill_badge("③ Predict", "idle")
	_make_stepper_clickable(_step_flow, "Go to Optical Flow setup", func() -> void:
		_select_page(0)
		_setup_page.focus_section("flow")
	)
	_make_stepper_clickable(_step_sindy, "Go to SINDy discovery & equations", func() -> void:
		_select_page(0)
		_setup_page.focus_section("sindy")
	)
	_make_stepper_clickable(_step_pred, "View SINDy predictions & field plots", func() -> void:
		if _n_frames > 0:
			_select_page(1)
		else:
			_select_page(0)
			_setup_page.focus_section("sindy")
	)
	step_hb.add_child(_step_flow)
	step_hb.add_child(_step_sindy)
	step_hb.add_child(_step_pred)
	_top_row1.add_child(step_hb)

	var spacer := Control.new()
	spacer.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_top_row1.add_child(spacer)

	# Right utility actions
	var settings_btn := Button.new()
	settings_btn.text = "Settings"
	settings_btn.theme_type_variation = "GhostButton"
	settings_btn.pressed.connect(_open_settings)
	_top_row1.add_child(settings_btn)

	_help_btn = Button.new()
	_help_btn.text = "About"
	_help_btn.theme_type_variation = "GhostButton"
	_help_btn.pressed.connect(func() -> void: _help_dialog.popup_centered())
	_top_row1.add_child(_help_btn)

	_run_all_btn = Button.new()
	_run_all_btn.text = "Run pipeline"
	_run_all_btn.theme_type_variation = "PrimaryButton"
	_run_all_btn.disabled = true
	_run_all_btn.pressed.connect(_run_full_pipeline)
	_top_row1.add_child(_run_all_btn)

	if OS.get_name() != "Android":
		_top_row1.add_child(preload("res://scripts/FlowEmblem.gd").new(Vector2(104, 26)))

	_top_row2 = HBoxContainer.new()
	_top_row2.add_theme_constant_override("separation", 8)
	_top_row2.visible = false
	top_vb.add_child(_top_row2)

	_build_pages(_root_vb)

	# --- Bottom status strip ---
	var foot := HBoxContainer.new()
	foot.add_theme_constant_override("separation", 10)
	_root_vb.add_child(foot)
	_build_status_widgets()
	foot.add_child(_status_dot)
	foot.add_child(_status_lbl)
	foot.add_child(_progress_bar)
	foot.add_child(_cancel_btn)
	foot.add_child(_backend_lbl)


## Phone shell: glass top bar (brand, Open, Run, pipeline steps, status), one page,
## and a bottom navigation bar that becomes a rail in landscape.
func _build_phone_shell() -> void:
	add_child(MobileUi.Backdrop.new())

	_outer_margin = MarginContainer.new()
	_outer_margin.set_anchors_preset(Control.PRESET_FULL_RECT)
	add_child(_outer_margin)

	_phone_box = BoxContainer.new()
	_phone_box.vertical = true
	_phone_box.add_theme_constant_override("separation", 10)
	_outer_margin.add_child(_phone_box)

	_root_vb = VBoxContainer.new()
	_root_vb.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_root_vb.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_root_vb.add_theme_constant_override("separation", 10)
	_phone_box.add_child(_root_vb)

	_top_card = UiKit.make_card(20, 12)
	_root_vb.add_child(_top_card)
	var top_vb := VBoxContainer.new()
	top_vb.add_theme_constant_override("separation", 10)
	_top_card.add_child(top_vb)

	_top_row1 = HBoxContainer.new()
	_top_row1.add_theme_constant_override("separation", 8)
	top_vb.add_child(_top_row1)
	var mark := TextureRect.new()
	if ResourceLoader.exists("res://icon.png"):
		mark.texture = load("res://icon.png")
	mark.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	mark.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	mark.custom_minimum_size = Vector2(30, 30)
	mark.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	_top_row1.add_child(mark)
	_brand_title = Label.new()
	_brand_title.text = "Drishti"
	_brand_title.theme_type_variation = "Heading"
	_brand_title.add_theme_font_size_override("font_size", 20)
	_brand_title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_brand_title.clip_text = true
	_top_row1.add_child(_brand_title)
	var open_btn := Button.new()
	open_btn.text = "Open"
	open_btn.tooltip_text = "Open a flow video"
	open_btn.pressed.connect(_pick_video)
	_top_row1.add_child(open_btn)
	_run_all_btn = Button.new()
	_run_all_btn.text = "Run"
	_run_all_btn.tooltip_text = "Run optical flow, SINDy and prediction"
	_run_all_btn.theme_type_variation = "PrimaryButton"
	_run_all_btn.custom_minimum_size = Vector2(88, 0)
	_run_all_btn.disabled = true
	_run_all_btn.pressed.connect(_run_full_pipeline)
	_top_row1.add_child(_run_all_btn)

	# Pipeline steps: tap to jump to the stage
	_phone_step_row = HBoxContainer.new()
	_phone_step_row.add_theme_constant_override("separation", 6)
	top_vb.add_child(_phone_step_row)
	_step_flow = UiKit.make_pill_badge("① Flow", "idle")
	_step_sindy = UiKit.make_pill_badge("② SINDy", "idle")
	_step_pred = UiKit.make_pill_badge("③ Predict", "idle")
	_make_stepper_clickable(_step_flow, "Optical flow settings", func() -> void:
		_select_page(0)
		_setup_page.focus_section("flow")
	)
	_make_stepper_clickable(_step_sindy, "SINDy discovery and equations", func() -> void:
		_select_page(0)
		_setup_page.focus_section("sindy")
	)
	_make_stepper_clickable(_step_pred, "Predictions and field plots", func() -> void:
		_select_page(1 if _n_frames > 0 else 0)
	)
	for b in [_step_flow, _step_sindy, _step_pred]:
		b.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		b.custom_minimum_size = Vector2(0, 36)
		_phone_step_row.add_child(b)

	_build_status_widgets()
	var status_row := HBoxContainer.new()
	status_row.add_theme_constant_override("separation", 8)
	top_vb.add_child(status_row)
	_status_dot.custom_minimum_size = Vector2(8, 8)
	status_row.add_child(_status_dot)
	_status_lbl.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	_status_lbl.clip_text = true
	status_row.add_child(_status_lbl)
	_cancel_btn.custom_minimum_size = Vector2(0, 40)
	status_row.add_child(_cancel_btn)
	_progress_bar.custom_minimum_size = Vector2(0, 6)
	_progress_bar.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	top_vb.add_child(_progress_bar)
	_backend_lbl.visible = false   # engine details live in About on the phone
	status_row.add_child(_backend_lbl)

	_build_pages(_root_vb)

	_phone_nav = MobileUi.nav_bar(PHONE_TABS, _on_phone_tab)
	_phone_box.add_child(_phone_nav)

	_phone_sheet = MobileUi.Sheet.new("More")
	if not OS.has_feature("android"):   # needs a PyTorch model; there is no PyTorch in the APK
		_phone_sheet.add_row("Inference", "Run a trained model on new frames", func() -> void: _select_page(4))
	_phone_sheet.add_row("Export", "Data, figures and project files", func() -> void: _select_page(5))
	_phone_sheet.add_row("Settings", "Storage, default backend, auto-save", _open_settings)
	_phone_sheet.add_row("About Drishti Vision", "Version, downloads, disclaimer", func() -> void: MobileUi.popup_fit(_help_dialog))
	_phone_sheet.closed.connect(func() -> void: MobileUi.nav_select(_phone_nav, PAGE_TO_TAB[_current_page]))
	add_child(_phone_sheet)
	MobileUi.install_touch_scroll(self)


func _on_phone_tab(tab: int) -> void:
	if tab == 4:
		MobileUi.nav_select(_phone_nav, 4)
		_phone_sheet.open()
		return
	_select_page(tab)


## Phone geometry: insets, portrait bar vs landscape rail, page flow.
func _layout_phone() -> void:
	var win := get_window()
	MobileUi.apply_density(win)
	var vs := get_viewport_rect().size
	_phone_land = vs.x > vs.y
	var ins := MobileUi.insets(win)
	_outer_margin.add_theme_constant_override("margin_top", int(ins["top"] + 8.0))
	_outer_margin.add_theme_constant_override("margin_bottom", int(ins["bottom"] + 8.0))
	_outer_margin.add_theme_constant_override("margin_left", int(ins["left"] + 10.0))
	_outer_margin.add_theme_constant_override("margin_right", int(ins["right"] + 10.0))
	_phone_sheet.bottom_inset = ins["bottom"]
	_phone_box.vertical = not _phone_land
	MobileUi.nav_set_rail(_phone_nav, _phone_land)
	_phone_box.move_child(_phone_nav, 0 if _phone_land else -1)
	_phone_step_row.visible = not _phone_land
	_brand_title.text = "Drishti" if vs.x < 380.0 else "Drishti Vision"


func _notification(what: int) -> void:
	if what == NOTIFICATION_WM_GO_BACK_REQUEST and _phone:
		if _phone_sheet != null and _phone_sheet.visible:
			_phone_sheet.close()
		elif MobileUi.close_top_dialog(self):
			pass
		elif _current_page != 0:
			_select_page(0)
		else:
			if _backend != null:
				_backend.shutdown()
			get_tree().quit()


func _build_pages(parent: Control) -> void:
	_page_host = Control.new()
	_page_host.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_page_host.size_flags_vertical = Control.SIZE_EXPAND_FILL
	parent.add_child(_page_host)

	_setup_page = SetupPage.new()
	_viz_page = VisualizePage.new()
	_rel_page = ReliabilityPage.new()
	_ml_page = MlPage.new()
	_infer_page = InferencePage.new()
	_export_page = ExportPage.new()
	for pg in [_setup_page, _viz_page, _rel_page, _ml_page, _infer_page, _export_page]:
		_page_host.add_child(pg)

	_connect_pages()


func _build_status_widgets() -> void:
	_status_dot = ColorRect.new()
	_status_dot.custom_minimum_size = Vector2(8, 8)
	_status_dot.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	_status_dot.color = UiTheme.WARNING

	_status_lbl = UiKit.caption_label("Starting analysis engine…")
	_status_lbl.size_flags_horizontal = Control.SIZE_EXPAND_FILL

	_progress_bar = ProgressBar.new()
	_progress_bar.custom_minimum_size = Vector2(180, 6)
	_progress_bar.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	_progress_bar.min_value = 0.0
	_progress_bar.max_value = 1.0
	_progress_bar.show_percentage = false
	_progress_bar.visible = false

	_cancel_btn = Button.new()
	_cancel_btn.text = "Cancel"
	_cancel_btn.theme_type_variation = "GhostButton"
	_cancel_btn.visible = false
	_cancel_btn.pressed.connect(func() -> void:
		_auto_chain = false
		_cancel_btn.disabled = true
		_set_status("Cancelling…", UiTheme.WARNING)
		_backend.call_rpc("cancel_job", {})
	)

	_backend_lbl = UiKit.caption_label("Optical Flow · PySINDy · FieldForge UI")


func _build_dialogs() -> void:
	_file_dialog = FileDialog.new()
	_file_dialog.access = FileDialog.ACCESS_FILESYSTEM
	_file_dialog.use_native_dialog = not OS.has_feature("android")
	if _phone:
		MobileUi.phone_file_dialog(_file_dialog)
	_file_dialog.file_selected.connect(func(p: String) -> void:
		if _file_cb.is_valid():
			_file_cb.call(p)
	)
	_file_dialog.dir_selected.connect(func(p: String) -> void:
		if _file_cb.is_valid():
			_file_cb.call(p)
	)
	add_child(_file_dialog)

	_roi_dialog = RoiDialog.new()
	_roi_dialog.calibration_applied.connect(_on_roi_applied)
	add_child(_roi_dialog)

	_settings_dialog = SettingsDialog.new()
	_settings_dialog.settings_saved.connect(func(d: Dictionary) -> void:
		_backend.call_rpc("save_settings", d, func(_r: Dictionary, err: Dictionary) -> void:
			if not err.is_empty():
				_show_error(str(err.get("message", "Failed to save settings")))
			else:
				_set_status("Settings saved.", UiTheme.SUCCESS)
		)
	)
	add_child(_settings_dialog)

	_help_dialog = AcceptDialog.new()
	_help_dialog.title = "About Drishti Vision"
	_help_dialog.min_size = Vector2i(340, 480) if _phone else Vector2i(540, 440)
	var about_vb := VBoxContainer.new()
	about_vb.add_theme_constant_override("separation", 10)
	_help_dialog.add_child(about_vb)
	var about_rt := RichTextLabel.new()
	about_rt.bbcode_enabled = true
	about_rt.selection_enabled = true
	about_rt.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	about_rt.size_flags_vertical = Control.SIZE_EXPAND_FILL
	about_rt.custom_minimum_size = Vector2(300, 420) if _phone else Vector2(500, 340)
	about_rt.add_theme_font_override("normal_font", UiTheme.make_font(500))
	about_rt.add_theme_font_override("bold_font", UiTheme.make_font(700))
	about_rt.add_theme_font_size_override("normal_font_size", 13)
	about_rt.add_theme_font_size_override("bold_font_size", 14)
	about_rt.add_theme_color_override("default_color", UiTheme.TEXT)
	about_rt.meta_clicked.connect(func(m): OS.shell_open(str(m)))
	about_rt.text = (
		"[b]Drishti Vision[/b]\n\n"
		+ "Video-based fluid-flow analysis application for extracting dense velocity fields "
		+ "via optical flow, discovering governing sparse nonlinear dynamics (SINDy), "
		+ "predicting flow evolution, and performing turbulence, spectral, modal (POD/DMD), "
		+ "and machine-learning diagnostics.\n\n"
		+ "Built with open-source software.\n\n"
		+ "[b]Downloads[/b]\n"
		+ "[url=https://turbulencerealm.com/downloads/]https://turbulencerealm.com/downloads/[/url]\n\n"
		+ "[b]Disclaimer[/b]\n"
		+ "This software is a scientific tool provided strictly for educational and research "
		+ "purposes only. It has not been validated against independent experimental tests, "
		+ "flight tests, or other engineering evaluations. It is provided \"AS IS\", without "
		+ "warranty of any kind. The author and this tool assume zero liability for any sort "
		+ "of damage, loss, or outcome arising from the use of this software."
	)
	about_vb.add_child(about_rt)
	add_child(_help_dialog)

	_error_dialog = AcceptDialog.new()
	_error_dialog.title = "Notice"
	_error_dialog.dialog_autowrap = true
	if _phone:
		_error_dialog.min_size = Vector2i(320, 0)
	add_child(_error_dialog)


func _connect_pages() -> void:
	_setup_page.open_video_requested.connect(_pick_video)
	_setup_page.open_roi_requested.connect(_open_roi_dialog)
	_setup_page.run_optical_flow_requested.connect(_run_optical_flow)
	_setup_page.run_sindy_requested.connect(_run_sindy)
	_setup_page.run_prediction_requested.connect(_run_prediction)
	_setup_page.run_cv_requested.connect(_run_cv)
	_setup_page.run_compare_requested.connect(_run_compare)
	_setup_page.preset_selected.connect(func(nm: String) -> void:
		_backend.call_rpc("load_preset", {"name": nm}, func(r: Dictionary, err: Dictionary) -> void:
			if err.is_empty():
				_setup_page.apply_preset_dict(r)
				_set_status("Applied preset: %s" % nm, UiTheme.SUCCESS)
		)
	)

	_rel_page.run_requested.connect(func(params: Dictionary) -> void:
		var req := params.duplicate()
		req["async"] = true
		req["config"] = _setup_page.get_sindy_config()
		_rel_page.set_busy(true)
		_set_busy(true, "Running uncertainty & out-of-distribution analysis…")
		_backend.call_rpc("run_reliability", req, func(_r: Dictionary, err: Dictionary) -> void:
			if not err.is_empty():
				_rel_page.set_busy(false)
				_set_busy(false)
				_show_error(str(err.get("message", "Uncertainty analysis failed")))
		)
	)
	_viz_page.plot_requested.connect(func(kind: String, fidx: int, params: Dictionary) -> void:
		var req := params.duplicate()
		req["kind"] = kind
		req["frame_idx"] = fidx
		_set_status("Rendering %s (frame %d)…" % [kind, fidx + 1], UiTheme.ACCENT)
		_backend.call_rpc("render_plot", req, func(r: Dictionary, err: Dictionary) -> void:
			if not err.is_empty():
				_viz_page.on_plot_error()
				_show_error(str(err.get("message", "Plot failed")))
				return
			_viz_page.on_plot_result(kind, r)
			_set_status("Rendered %s." % kind, UiTheme.SUCCESS)
		)
	)
	_viz_page.stats_requested.connect(func(fidx: int, nu: float, lscale: float) -> void:
		_backend.call_rpc("get_turbulence_stats", {"frame_idx": fidx, "nu": nu, "length_scale": lscale}, func(r: Dictionary, err: Dictionary) -> void:
			if not err.is_empty():
				_set_status("Stats error: %s" % str(err.get("message", "Failed")), UiTheme.ERROR)
				return
			_viz_page.on_stats_result(r)
		)
	)
	_viz_page.table_requested.connect(func(fidx: int) -> void:
		_backend.call_rpc("get_data_table", {"frame_idx": fidx, "limit": 120}, func(r: Dictionary, err: Dictionary) -> void:
			if not err.is_empty():
				_set_status("Table error: %s" % str(err.get("message", "Failed")), UiTheme.ERROR)
				return
			_viz_page.on_table_result(r)
		)
	)

	_ml_page.run_ml_requested.connect(func(key: String, params: Dictionary) -> void:
		_set_busy(true, "Running ML model: %s…" % key)
		_backend.call_rpc("run_ml_model", {"model_key": key, "params": params, "async": true}, func(_r: Dictionary, err: Dictionary) -> void:
			if not err.is_empty():
				_set_busy(false)
				_show_error(str(err.get("message", "ML model failed")))
		)
	)
	_ml_page.export_ml_requested.connect(func() -> void:
		_pick_file(FileDialog.FILE_MODE_SAVE_FILE, PackedStringArray(["*.pt ; PyTorch checkpoint", "*.onnx ; ONNX model"]), func(p: String) -> void:
			var fmts := ["onnx"] if p.to_lower().ends_with(".onnx") else ["pt"]
			_backend.call_rpc("export_ml_model", {"path": p, "formats": fmts}, func(_r: Dictionary, err: Dictionary) -> void:
				if not err.is_empty():
					_show_error(str(err.get("message", "Export failed")))
				else:
					_set_status("Exported ML model to %s" % p, UiTheme.SUCCESS)
			)
		)
	)

	_infer_page.load_model_requested.connect(func() -> void:
		_pick_file(FileDialog.FILE_MODE_OPEN_FILE, PackedStringArray(["*.pt ; PyTorch checkpoint"]), func(p: String) -> void:
			_set_status("Loading trained model %s…" % p.get_file(), UiTheme.ACCENT)
			_backend.call_rpc("load_ml_model", {"path": p}, func(r: Dictionary, err: Dictionary) -> void:
				if not err.is_empty():
					_show_error(str(err.get("message", "Could not load model")))
					return
				_infer_page.on_model_loaded(r)
				_set_status("Loaded %s for inference." % str(r.get("model_class", "model")), UiTheme.SUCCESS)
			)
		)
	)
	_infer_page.use_last_model_requested.connect(func() -> void:
		_backend.call_rpc("use_last_ml_model", {}, func(r: Dictionary, err: Dictionary) -> void:
			if not err.is_empty():
				_show_error(str(err.get("message", "No trained model available")))
				return
			_infer_page.on_model_loaded(r)
			_set_status("Attached in-session %s for inference." % str(r.get("model_class", "model")), UiTheme.SUCCESS)
		)
	)
	_infer_page.run_inference_requested.connect(func(params: Dictionary) -> void:
		var req := params.duplicate()
		req["async"] = true
		_set_busy(true, "Running surrogate inference…")
		_backend.call_rpc("run_ml_inference", req, func(_r: Dictionary, err: Dictionary) -> void:
			if not err.is_empty():
				_infer_page.on_inference_error()
				_set_busy(false)
				_show_error(str(err.get("message", "Inference failed")))
		)
	)
	_infer_page.export_field_requested.connect(func() -> void:
		_pick_file(
			FileDialog.FILE_MODE_SAVE_FILE,
			PackedStringArray([
				"*.npz ; NumPy velocity archive (.npz)",
				"*.csv ; CSV velocity grid (.csv)",
				"*.png ; Velocity field image (.png)",
			]),
			func(p: String) -> void:
				var lp := p.to_lower()
				var kind := "npz"
				if lp.ends_with(".csv"):
					kind = "csv"
				elif lp.ends_with(".png"):
					kind = "png"
				_backend.call_rpc("export_inference_field", {"path": p, "kind": kind}, func(r: Dictionary, err: Dictionary) -> void:
					if not err.is_empty():
						_show_error(str(err.get("message", "Export failed")))
					else:
						_set_status(str(r.get("message", "Exported inferred field to %s" % p)), UiTheme.SUCCESS)
				)
		)
	)

	_export_page.export_requested.connect(func(kind: String, is_dir: bool, ext: String) -> void:
		var mode := FileDialog.FILE_MODE_OPEN_DIR if is_dir else FileDialog.FILE_MODE_SAVE_FILE
		var filt := PackedStringArray([ext]) if ext != "" else PackedStringArray()
		_pick_file(mode, filt, func(p: String) -> void:
			_set_busy(true, "Exporting %s…" % kind)
			_backend.call_rpc("export_data", {"kind": kind, "path": p, "async": true}, func(_r: Dictionary, err: Dictionary) -> void:
				if not err.is_empty():
					_set_busy(false)
					_show_error(str(err.get("message", "Export failed")))
			)
		)
	)
	_export_page.save_project_requested.connect(func() -> void:
		_pick_file(FileDialog.FILE_MODE_SAVE_FILE, PackedStringArray(["*.trsindy ; Drishti Vision Project"]), func(p: String) -> void:
			_backend.call_rpc("save_project", {"path": p, "bundle_mmaps": true}, func(r: Dictionary, err: Dictionary) -> void:
				if not err.is_empty():
					_show_error(str(err.get("message", "Save failed")))
				else:
					_set_status("Saved project: %s" % str(r.get("path", p)), UiTheme.SUCCESS)
			)
		)
	)
	_export_page.load_project_requested.connect(func() -> void:
		_pick_file(FileDialog.FILE_MODE_OPEN_FILE, PackedStringArray(["*.trsindy ; Drishti Vision Project"]), func(p: String) -> void:
			_backend.call_rpc("load_project", {"path": p}, func(r: Dictionary, err: Dictionary) -> void:
				if not err.is_empty():
					_show_error(str(err.get("message", "Load failed")))
				else:
					_apply_loaded_project(r, p)
			)
		)
	)
	_export_page.save_preset_requested.connect(func(nm: String, desc: String) -> void:
		_backend.call_rpc("save_preset", {
			"name": nm,
			"description": desc,
			"optical_flow": _setup_page.get_flow_config(),
			"sindy": _setup_page.get_sindy_config(),
		}, func(_r: Dictionary, err: Dictionary) -> void:
			if not err.is_empty():
				_show_error(str(err.get("message", "Failed to save preset")))
				return
			_set_status("Saved preset: %s" % nm, UiTheme.SUCCESS)
			_refresh_presets()
		)
	)


func _make_stepper_clickable(badge: PanelContainer, tip: String, on_click: Callable) -> void:
	badge.mouse_filter = Control.MOUSE_FILTER_STOP
	badge.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	badge.tooltip_text = tip
	badge.gui_input.connect(func(ev: InputEvent) -> void:
		if ev is InputEventMouseButton and ev.button_index == MOUSE_BUTTON_LEFT and ev.pressed:
			on_click.call()
	)


func _select_page(idx: int) -> void:
	_current_page = clampi(idx, 0, PAGES.size() - 1)
	var pages := [_setup_page, _viz_page, _rel_page, _ml_page, _infer_page, _export_page]
	for i in pages.size():
		pages[i].visible = (i == _current_page)
		if _phone:
			continue
		var b := _nav_btns[i]
		b.set_pressed_no_signal(i == _current_page)
		if i == _current_page:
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
	if _phone:
		MobileUi.nav_select(_phone_nav, PAGE_TO_TAB[_current_page])
	if _current_page != 4 and _infer_page != null:
		_infer_page.stop_playback()
	if _current_page == 5:
		_refresh_history()


func _on_viewport_resized() -> void:
	if _phone:
		_apply_responsive()
		return
	var want_mobile := OS.has_feature("android") or OS.get_environment("TR_MOBILE") == "1" or get_viewport_rect().size.x < 860.0
	if want_mobile != _is_mobile:
		_is_mobile = want_mobile
		_apply_responsive()


func _apply_responsive() -> void:
	if _phone:
		_layout_phone()
		var narrow := not _phone_land
		for pg in [_setup_page, _viz_page, _rel_page, _ml_page, _infer_page, _export_page]:
			pg.set_mobile(narrow)
		return
	var pad := 6 if _is_mobile else 12
	for side in ["margin_left", "margin_right", "margin_top", "margin_bottom"]:
		_outer_margin.add_theme_constant_override(side, pad)
	_root_vb.add_theme_constant_override("separation", 6 if _is_mobile else 12)

	var nav_track := _top_row1.get_node_or_null("NavTrack")
	if nav_track == null:
		nav_track = _top_row2.get_node_or_null("NavTrack")
	var stepper := _top_row1.get_node_or_null("Stepper")
	if stepper != null:
		stepper.visible = not _is_mobile
	_brand_title.text = "Drishti"
	_help_btn.visible = not _is_mobile
	_run_all_btn.text = "Run" if _is_mobile else "Run pipeline"
	_backend_lbl.visible = not _is_mobile
	for i in _nav_btns.size():
		var nb := _nav_btns[i]
		nb.size_flags_horizontal = Control.SIZE_EXPAND_FILL if _is_mobile else Control.SIZE_SHRINK_BEGIN
		nb.text = PAGE_LABELS_SHORT[i] if _is_mobile else PAGE_LABELS[i]
		nb.tooltip_text = PAGE_LABELS[i]

	if _is_mobile and nav_track != null and nav_track.get_parent() != _top_row2:
		nav_track.reparent(_top_row2)
		nav_track.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		_top_row2.visible = true
	elif not _is_mobile and nav_track != null and nav_track.get_parent() != _top_row1:
		nav_track.reparent(_top_row1)
		_top_row1.move_child(nav_track, 1)
		nav_track.size_flags_horizontal = Control.SIZE_SHRINK_BEGIN
		_top_row2.visible = false

	_setup_page.set_mobile(_is_mobile)
	_viz_page.set_mobile(_is_mobile)
	_rel_page.set_mobile(_is_mobile)
	_ml_page.set_mobile(_is_mobile)
	_infer_page.set_mobile(_is_mobile)
	_export_page.set_mobile(_is_mobile)


# ------------------------------------------------------------------
#  Backend lifecycle & events
# ------------------------------------------------------------------
func _on_backend_ready(info: Dictionary) -> void:
	var ver := str(info.get("version", "3.0"))
	var backs: Array = info.get("backends", ["farneback"])
	_setup_page.set_backends(backs)
	_setup_page.set_presets(info.get("presets", []))
	_backend_lbl.text = "Core v%s · %d backends · %s" % [
		ver, backs.size(),
		"PyTorch ready" if bool(info.get("torch_available", false)) else "Core scientific stack",
	]
	_set_status("Ready. Open a flow video to begin.", UiTheme.SUCCESS)

	_backend.call_rpc("get_ml_models", {}, func(r: Dictionary, err: Dictionary) -> void:
		if err.is_empty():
			_ml_page.load_specs(r)
	)

	if _splash != null:
		_splash.step(1.0, "Ready")
		_splash.finish(0.35)

	# Auto-load demo video if TR_DEMO is provided
	if _tour_mode:
		_run_tour()
	elif _demo_video != "" and not _demo_started:
		_demo_started = true
		_open_video_path(_demo_video, true)


func _on_startup_progress(seconds: int) -> void:
	if _splash == null or seconds < 3:
		return
	var frac := 0.25 + 0.65 * (1.0 - exp(-float(seconds) / 60.0))
	var note := "Starting analysis engine · %d s" % seconds
	if seconds >= 15:
		note += "\nThe first launch unpacks the scientific libraries; this can take a few minutes"
	_splash.step(frac, note)


func _on_backend_error(msg: String) -> void:
	_auto_chain = false
	_set_busy(false)
	_set_status("Backend error: %s" % msg, UiTheme.ERROR)
	if _splash != null:
		_splash.finish(0.1)
	_show_error(msg)


func _on_backend_event(ev: Dictionary) -> void:
	var kind := str(ev.get("event", ""))
	var job := str(ev.get("job", ""))
	if kind == "progress":
		if _cancel_btn.visible:
			_progress_bar.visible = true
			_progress_bar.value = float(ev.get("fraction", 0.0))
			_set_status("%s (%d / %d)…" % [str(ev.get("stage", job)).capitalize(), int(ev.get("current", 0)), int(ev.get("total", 1))], UiTheme.ACCENT)
	elif kind == "preview":
		_setup_page.on_preview_frame(str(ev.get("png", "")), int(ev.get("frame", 0)))
	elif kind == "log":
		if job == "ml":
			_ml_page.append_log(str(ev.get("message", "")))
	elif kind == "error":
		_auto_chain = false
		_set_busy(false)
		var err: Dictionary = ev.get("error", {})
		var emsg := str(err.get("message", "Unknown"))
		var is_cancel := emsg.to_lower().contains("cancelled")
		var badge_state := "idle" if is_cancel else "error"
		if job == "optical_flow":
			UiKit.set_badge_state(_step_flow, "① Flow", badge_state)
		elif job == "sindy":
			UiKit.set_badge_state(_step_sindy, "② SINDy", badge_state)
		elif job == "prediction":
			UiKit.set_badge_state(_step_pred, "③ Predict", badge_state)
		elif job == "inference":
			_infer_page.on_inference_error()
		elif job == "reliability":
			_rel_page.set_busy(false)
		if is_cancel:
			_set_status("Cancelled %s." % job.replace("_", " "), UiTheme.WARNING)
		else:
			_set_status("Error in %s: %s" % [job, emsg], UiTheme.ERROR)
			_show_error(emsg)
	elif kind == "done":
		_set_busy(false)
		var res: Dictionary = ev.get("result", {})
		_handle_job_done(job, res)


func _handle_job_done(job: String, res: Dictionary) -> void:
	_tour_last_done = job
	match job:
		"optical_flow":
			_n_frames = int(res.get("frames", 0))
			_setup_page.on_optical_flow_done(res)
			_viz_page.set_flow_available(_n_frames)
			_rel_page.set_flow_available(_n_frames)
			_rel_page.clear_results()
			_ml_page.set_flow_available(_n_frames > 0)
			_infer_page.set_flow_available(_n_frames)
			_export_page.set_export_enabled(_n_frames > 0)
			UiKit.set_badge_state(_step_flow, "① Flow", "done")
			UiKit.set_badge_state(_step_sindy, "② SINDy", "idle")
			UiKit.set_badge_state(_step_pred, "③ Predict", "idle")
			_set_status("Optical flow complete (%d frames)." % _n_frames, UiTheme.SUCCESS)
			if _auto_chain:
				_run_sindy(_setup_page.get_sindy_config())
		"sindy":
			_setup_page.on_sindy_done(res)
			_rel_page.clear_results()
			UiKit.set_badge_state(_step_sindy, "② SINDy", "done")
			UiKit.set_badge_state(_step_pred, "③ Predict", "idle")
			if _auto_chain:
				_set_status("SINDy fit complete (%d active terms) — running predictions…" % int(res.get("n_terms", 0)), UiTheme.SUCCESS)
				_run_prediction(false, _setup_page.is_free_rollout())
			else:
				_set_status("SINDy fit complete (%d active terms). Ready to Predict, Cross-validate, or Compare." % int(res.get("n_terms", 0)), UiTheme.SUCCESS)
		"prediction":
			_setup_page.on_prediction_done(res)
			UiKit.set_badge_state(_step_pred, "③ Predict", "done")
			if bool(res.get("diverged", false)):
				_set_status("SINDy free rollout diverged and was clipped (try higher threshold or simpler library).", UiTheme.WARNING)
			else:
				_set_status("SINDy prediction complete.", UiTheme.SUCCESS)
			_auto_chain = false
			_viz_page.set_flow_available(_n_frames)
			if _demo_video != "":
				_refresh_history()
				_demo_ready_for_shot = true
		"reliability":
			_rel_page.set_busy(false)
			_rel_page.on_result(res)
			var cv: Dictionary = res.get("coverage", {})
			var ood_n := (res.get("ood", {}).get("flagged_frames", []) as Array).size()
			if cv.get("test", null) != null:
				_set_status("Uncertainty: %.0f%% of test points inside the 95%% band · %d OOD frame(s)." % [float(cv["test"]) * 100.0, ood_n], UiTheme.SUCCESS)
			else:
				_set_status("Uncertainty analysis complete · %d OOD frame(s)." % ood_n, UiTheme.SUCCESS)
		"cross_validation":
			_setup_page.on_cv_done(res)
			_set_status("Cross-validation complete.", UiTheme.SUCCESS)
		"model_comparison":
			_setup_page.on_compare_done(res)
			_set_status("Model comparison complete.", UiTheme.SUCCESS)
		"ml":
			_ml_page.on_ml_result(res)
			var mkey := str(res.get("model_key", ""))
			if not (mkey in ["causal", "ensemble", "pod_ridge", "mlp_surrogate", "rf_sensor"]):
				_infer_page.set_last_trained_available(true)
			_set_status("ML evaluation complete.", UiTheme.SUCCESS)
		"inference":
			_infer_page.on_inference_result(res)
			_set_status("Surrogate inference complete.", UiTheme.SUCCESS)
		"export":
			var msg := str(res.get("message", "Export complete."))
			_export_page.set_status(msg)
			_set_status(msg, UiTheme.SUCCESS)


# ------------------------------------------------------------------
#  Actions
# ------------------------------------------------------------------
func _pick_file(mode: FileDialog.FileMode, filters: PackedStringArray, cb: Callable) -> void:
	var ext := str(filters[0]).get_slice(";", 0).strip_edges().trim_prefix("*") if filters.size() > 0 else ""
	_file_cb = cb
	_file_dialog.file_mode = mode
	_file_dialog.filters = filters
	if _phone:
		MobileUi.popup_file(_file_dialog, ext.contains("mp4"), MobileUi.suggest_name(_video_name, ext, "drishti"))
	else:
		_file_dialog.popup_centered_ratio(0.65)


func _pick_video() -> void:
	_pick_file(FileDialog.FILE_MODE_OPEN_FILE, PackedStringArray(["*.mp4, *.avi, *.mov, *.mkv ; Video files"]), func(p: String) -> void:
		_open_video_path(p, false)
	)


func _open_video_path(path: String, auto_run: bool) -> void:
	var resolved_path := path
	if OS.has_feature("android") and path.begins_with("content://") and Engine.has_singleton("TRPython"):
		var cached := str(Engine.get_singleton("TRPython").copyUriToCache(path))
		if cached != "":
			resolved_path = cached
	_video_name = resolved_path.get_file()
	_set_status("Opening %s…" % resolved_path.get_file(), UiTheme.ACCENT)
	_backend.call_rpc("open_video", {"path": resolved_path}, func(r: Dictionary, err: Dictionary) -> void:
		if not err.is_empty():
			_show_error(str(err.get("message", "Could not open video")))
			return
		_video_info = r
		_roi_box = r.get("default_roi", [])
		_n_frames = 0
		_roi_dialog.clear_calibration_line()
		_setup_page.on_video_loaded(r, _calib_m / maxf(_calib_px, 1e-6))
		if _phone:
			_setup_page.show_preview_top(false)
		_viz_page.set_flow_available(0)
		_rel_page.set_flow_available(0)
		_rel_page.clear_results()
		_ml_page.set_flow_available(false)
		_infer_page.set_flow_available(0)
		_export_page.set_export_enabled(false)
		_run_all_btn.disabled = false
		UiKit.set_badge_state(_step_flow, "① Flow", "idle")
		UiKit.set_badge_state(_step_sindy, "② SINDy", "idle")
		UiKit.set_badge_state(_step_pred, "③ Predict", "idle")
		_set_status("Loaded %s." % str(r.get("filename", "")), UiTheme.SUCCESS)
		if auto_run:
			_run_full_pipeline()
	)


func _apply_loaded_project(r: Dictionary, p: String) -> void:
	_auto_chain = false
	_video_info = r.get("video_info", {}) if r.get("video_info") is Dictionary else {}
	var rb: Variant = r.get("roi_box", [])
	_roi_box = rb if rb is Array else []
	_calib_px = maxf(float(r.get("calib_px", 100.0)), 1e-6)
	_calib_m = maxf(float(r.get("calib_m", 0.1)), 1e-9)
	_n_frames = int(r.get("n_frames", 0))
	var has_flow := bool(r.get("has_flow", false)) and _n_frames > 0
	var has_sindy := bool(r.get("has_sindy", false))
	var has_pred := bool(r.get("has_prediction", false))

	_roi_dialog.clear_calibration_line()
	_setup_page.on_project_loaded(r)
	_viz_page.set_flow_available(_n_frames if has_flow else 0)
	_rel_page.set_flow_available(_n_frames if has_flow else 0)
	_ml_page.set_flow_available(has_flow)
	_infer_page.set_flow_available(_n_frames if has_flow else 0)
	_export_page.set_export_enabled(has_flow)
	_export_page.set_history(r.get("history", []))
	_run_all_btn.disabled = _video_info.is_empty()

	UiKit.set_badge_state(_step_flow, "① Flow", "done" if has_flow else "idle")
	UiKit.set_badge_state(_step_sindy, "② SINDy", "done" if has_sindy else "idle")
	UiKit.set_badge_state(_step_pred, "③ Predict", "done" if has_pred else "idle")
	_set_status("Loaded project: %s" % p.get_file(), UiTheme.SUCCESS)


func _open_roi_dialog() -> void:
	if _video_info.is_empty():
		return
	_roi_dialog.open_for_video(
		str(_video_info.get("first_frame_png", "")),
		int(_video_info.get("width", 640)),
		int(_video_info.get("height", 480)),
		_roi_box,
		_calib_px,
		_calib_m,
	)


func _on_roi_applied(roi: Array, c_px: float, c_m: float) -> void:
	_roi_box = roi
	_calib_px = c_px
	_calib_m = c_m
	_backend.call_rpc("set_roi_calibration", {"roi_box": roi, "calib_px": c_px, "calib_m": c_m}, func(r: Dictionary, err: Dictionary) -> void:
		if not err.is_empty():
			_show_error(str(err.get("message", "Calibration failed")))
			return
		_setup_page.on_roi_updated(r)
		_set_status("Updated ROI & calibration.", UiTheme.SUCCESS)
	)


func _run_full_pipeline() -> void:
	_auto_chain = true
	_run_optical_flow(_setup_page.get_flow_config())


func _run_optical_flow(cfg: Dictionary) -> void:
	if _phone:
		_select_page(0)
		_setup_page.show_preview_top(true)
	UiKit.set_badge_state(_step_flow, "① Flow", "active")
	_set_busy(true, "Running optical flow…")
	_backend.call_rpc("run_optical_flow", {"config": cfg, "async": true}, func(_r: Dictionary, err: Dictionary) -> void:
		if not err.is_empty():
			_set_busy(false)
			_auto_chain = false
			UiKit.set_badge_state(_step_flow, "① Flow", "error")
			_show_error(str(err.get("message", "Optical flow failed")))
	)


func _run_sindy(cfg: Dictionary) -> void:
	UiKit.set_badge_state(_step_sindy, "② SINDy", "active")
	_set_busy(true, "Fitting SINDy sparse equations…")
	_backend.call_rpc("run_sindy", {"config": cfg, "async": true}, func(_r: Dictionary, err: Dictionary) -> void:
		if not err.is_empty():
			_set_busy(false)
			_auto_chain = false
			UiKit.set_badge_state(_step_sindy, "② SINDy", "error")
			_show_error(str(err.get("message", "SINDy fit failed")))
	)


func _run_prediction(flip: bool, free_rollout: bool = false) -> void:
	UiKit.set_badge_state(_step_pred, "③ Predict", "active")
	_set_busy(true, "Running SINDy free rollout…" if free_rollout else "Predicting flow dynamics…")
	_backend.call_rpc("run_prediction", {"flip": flip, "free_rollout": free_rollout, "async": true}, func(_r: Dictionary, err: Dictionary) -> void:
		if not err.is_empty():
			_set_busy(false)
			_auto_chain = false
			UiKit.set_badge_state(_step_pred, "③ Predict", "error")
			_show_error(str(err.get("message", "Prediction failed")))
	)


func _run_cv(cfg: Dictionary, k: int) -> void:
	_set_busy(true, "Running %d-fold cross-validation…" % k)
	_backend.call_rpc("run_cross_validation", {"config": cfg, "k": k, "async": true}, func(_r: Dictionary, err: Dictionary) -> void:
		if not err.is_empty():
			_set_busy(false)
			_show_error(str(err.get("message", "Cross-validation failed")))
	)


func _run_compare() -> void:
	_set_busy(true, "Comparing SINDy libraries & optimizers…")
	_backend.call_rpc("run_model_comparison", {"async": true}, func(_r: Dictionary, err: Dictionary) -> void:
		if not err.is_empty():
			_set_busy(false)
			_show_error(str(err.get("message", "Comparison failed")))
	)


func _open_settings() -> void:
	_backend.call_rpc("get_settings", {}, func(r: Dictionary, err: Dictionary) -> void:
		if err.is_empty():
			_settings_dialog.load_from_dict(r, _backend.server_info.get("backends", []))
	)


func _refresh_presets() -> void:
	_backend.call_rpc("list_presets", {}, func(r: Dictionary, err: Dictionary) -> void:
		if err.is_empty():
			_setup_page.set_presets(r.get("presets", []))
	)


func _refresh_history() -> void:
	_backend.call_rpc("get_session_state", {}, func(r: Dictionary, err: Dictionary) -> void:
		if err.is_empty():
			_export_page.set_history(r.get("history", []))
	)


func _set_busy(busy: bool, msg: String = "") -> void:
	_progress_bar.visible = busy
	_cancel_btn.visible = busy
	_cancel_btn.disabled = not busy
	_run_all_btn.disabled = busy or _video_info.is_empty()
	_setup_page.set_busy(busy)
	_ml_page.set_busy(busy)
	_infer_page.set_busy(busy)
	_export_page.set_busy(busy)
	if busy:
		_progress_bar.value = 0.0
		if msg != "":
			_set_status(msg, UiTheme.ACCENT)


func _set_status(msg: String, dot_col: Color) -> void:
	_status_lbl.text = msg
	_status_dot.color = dot_col


func _show_error(msg: String) -> void:
	if _shot_path != "":
		push_error("[Drishti Vision] " + msg)
		return
	_error_dialog.dialog_text = msg
	MobileUi.popup_fit(_error_dialog)


# ------------------------------------------------------------------
#  Automated screenshot hook (TR_SHOT / TR_SHOT_FRAMES / TR_DEMO)
# ------------------------------------------------------------------
func _process(_delta: float) -> void:
	_tour_frame += 1
	if _shot_path == "" or _shot_frames_left < 0:
		return
	if _demo_video != "" and not _demo_ready_for_shot:
		return
	_shot_frames_left -= 1
	if _shot_frames_left == 0:
		var img := get_viewport().get_texture().get_image()
		if img != null:
			img.save_png(_shot_path)
		_backend.shutdown()
		get_tree().quit(0)


## Tour: wait until no backend job is running (a click while busy is refused).
func _wait_idle(max_frames: int = 20000) -> void:
	var n := 0
	while _cancel_btn.visible and n < max_frames:
		await get_tree().process_frame
		n += 1


func _wait_job(job_name: String, max_frames: int = 360) -> void:
	var n := 0
	while _tour_last_done != job_name and n < max_frames:
		await get_tree().process_frame
		n += 1


func _run_tour() -> void:
	var vid := OS.get_environment("TR_TOUR_VIDEO").strip_edges()
	if vid == "":
		vid = "/mnt/StorageDrive/TR-SINDY/docs/film/candle_tour.mp4"
	await _tour_cursor.wait_frames(12)
	print("TOUR_MARK setup ", _tour_frame)
	await _tour_cursor.click_control(_setup_page._btn_open, 14, 6)
	_open_video_path(vid, false)
	await _tour_cursor.wait_frames(28)

	# Click ROI & scale dialog, show ROI drag & scale calibration
	await _tour_cursor.click_control(_setup_page._btn_roi, 16, 8)
	_open_roi_dialog()
	await _tour_cursor.wait_frames(18)
	# ROI covers the whole smoke plume over the clip: the smoke spans x 131-421
	# from the top of the frame down to the flame (y ~311); the box adds a small
	# margin and stops just above the candle's wax top (y 322).
	var roi_tour := [120, 0, 436, 318]
	var va := Vector2(roi_tour[0], roi_tour[1])
	var vb := Vector2(roi_tour[2], roi_tour[3])
	var pa: Vector2 = _roi_dialog.tour_vid_to_viewport(va)
	var pb: Vector2 = _roi_dialog.tour_vid_to_viewport(vb)
	await _tour_cursor.move_to(pa, 14)
	_tour_cursor.trigger_click()
	for i in range(1, 25):
		var u := float(i) / 24.0
		var p := pa.lerp(pb, u)
		_tour_cursor.set_pos(p)
		_roi_dialog.tour_set_roi(va, va.lerp(vb, u))
		await get_tree().process_frame
	await _tour_cursor.wait_frames(20)
	# Spatial calibration: switch to Calibration Line and draw across the candle's
	# diameter (24 px edge to edge at row 338); a standard votive candle is
	# 38 mm across -> 0.038 m / 24 px = 0.00158 m/px.
	print("TOUR_MARK calibrate ", _tour_frame)
	var lb: Button = _roi_dialog.tour_line_button()
	await _tour_cursor.move_to(_roi_dialog.tour_control_pos(lb), 16)
	_tour_cursor.trigger_click()
	_roi_dialog.tour_set_mode(1)
	await _tour_cursor.wait_frames(14)
	var la := Vector2(303, 338)
	var lb_v := Vector2(327, 338)
	var qa: Vector2 = _roi_dialog.tour_vid_to_viewport(la)
	var qb: Vector2 = _roi_dialog.tour_vid_to_viewport(lb_v)
	await _tour_cursor.move_to(qa, 14)
	_tour_cursor.trigger_click()
	for i in range(1, 25):
		var u := float(i) / 24.0
		_tour_cursor.set_pos(qa.lerp(qb, u))
		_roi_dialog.tour_set_cal_line(la, la.lerp(lb_v, u))
		await get_tree().process_frame
	await _tour_cursor.wait_frames(24)
	# Type the candle's real diameter into Known length (m)
	await _tour_cursor.move_to(_roi_dialog.tour_control_pos(_roi_dialog.tour_known_field()), 14)
	_tour_cursor.trigger_click()
	await _tour_cursor.wait_frames(8)
	_roi_dialog.tour_set_known_m(0.038)
	await _tour_cursor.wait_frames(40)
	await _tour_cursor.move_to(_roi_dialog.tour_control_pos(_roi_dialog.get_ok_button()), 16)
	_tour_cursor.trigger_click()
	await _tour_cursor.wait_frames(6)
	_roi_dialog.tour_apply()
	await _tour_cursor.wait_frames(24)

	# Run optical flow
	_tour_last_done = ""
	await _tour_cursor.click_control(_setup_page._btn_flow, 16, 8)
	_run_optical_flow(_setup_page.get_flow_config())
	print("TOUR_MARK wait_optical_flow ", _tour_frame)
	await _wait_job("optical_flow", 20000)
	print("TOUR_MARK done_optical_flow ", _tour_frame)
	await _tour_cursor.wait_frames(30)

	# SINDy discovery
	print("TOUR_MARK sindy ", _tour_frame)
	_tour_last_done = ""
	await _tour_cursor.click_control(_setup_page._btn_sindy, 16, 8)
	_run_sindy(_setup_page.get_sindy_config())
	print("TOUR_MARK wait_sindy ", _tour_frame)
	await _wait_job("sindy", 20000)
	print("TOUR_MARK done_sindy ", _tour_frame)
	_tour_last_done = ""
	_run_prediction(false, false)
	print("TOUR_MARK wait_prediction ", _tour_frame)
	await _wait_job("prediction", 20000)
	print("TOUR_MARK done_prediction ", _tour_frame)
	await _tour_cursor.wait_frames(42)

	# Visualization tab
	print("TOUR_MARK viz ", _tour_frame)
	await _tour_cursor.click_control(_nav_btns[1], 18, 8)
	_select_page(1)
	await _tour_cursor.wait_frames(36)
	# Switch plot dropdown to Vorticity if available
	if _viz_page._kind_opt != null and _viz_page._kind_opt.item_count > 2:
		await _tour_cursor.click_control(_viz_page._kind_opt, 16, 6)
		_viz_page._kind_opt.select(2)
		_viz_page._kind_opt.item_selected.emit(2)
		await _tour_cursor.wait_frames(40)

	# Reliability tab: ensemble uncertainty band and out-of-distribution check
	print("TOUR_MARK rel ", _tour_frame)
	await _tour_cursor.click_control(_nav_btns[2], 18, 8)
	_select_page(2)
	await _tour_cursor.wait_frames(30)
	_rel_page.tour_set_members(6)
	await _wait_idle()
	_tour_last_done = ""
	await _tour_cursor.click_control(_rel_page.tour_run_button(), 16, 8)
	_rel_page._on_run()
	print("TOUR_MARK relwait ", _tour_frame)
	await _wait_job("reliability", 20000)
	print("TOUR_MARK reldone ", _tour_frame)
	await _tour_cursor.wait_frames(36)
	for i in range(0, 90):
		_rel_page.tour_scroll_to(i * 14)
		await get_tree().process_frame
	await _tour_cursor.wait_frames(30)
	for i in range(90, 160):
		_rel_page.tour_scroll_to(i * 14)
		await get_tree().process_frame
	await _tour_cursor.wait_frames(30)

	# ML Models & Inference tabs
	print("TOUR_MARK ml ", _tour_frame)
	await _tour_cursor.click_control(_nav_btns[3], 18, 8)
	_select_page(3)
	await _tour_cursor.wait_frames(30)
	# Train the Navier-Stokes PINN on the measured plume field
	var pidx := 0
	for i in _ml_page._specs.size():
		if str(_ml_page._specs[i].get("key", "")) == "pinn":
			pidx = i
			break
	await _tour_cursor.click_control(_ml_page._model_opt, 16, 6)
	_ml_page._model_opt.select(pidx)
	_ml_page._on_model_selected(pidx)
	await _tour_cursor.wait_frames(40)
	await _wait_idle()
	_tour_last_done = ""
	await _tour_cursor.click_control(_ml_page._run_btn, 16, 8)
	_ml_page._on_run_pressed()
	print("TOUR_MARK mlwait ", _tour_frame)
	await _wait_job("ml", 60000)
	print("TOUR_MARK mldone ", _tour_frame)
	await _tour_cursor.wait_frames(72)

	# Inference: attach the PINN just trained and run it on the clip
	print("TOUR_MARK infer ", _tour_frame)
	await _tour_cursor.click_control(_nav_btns[4], 14, 8)
	_select_page(4)
	await _tour_cursor.wait_frames(30)
	await _tour_cursor.click_control(_infer_page._use_last_btn, 16, 8)
	_infer_page.use_last_model_requested.emit()
	var nwait := 0
	while not _infer_page._has_model and nwait < 2000:
		await get_tree().process_frame
		nwait += 1
	await _tour_cursor.wait_frames(30)
	_tour_last_done = ""
	await _tour_cursor.click_control(_infer_page._run_btn, 16, 8)
	_infer_page._on_run_pressed()
	await _wait_job("inference", 20000)
	print("TOUR_MARK inferdone ", _tour_frame)
	await _tour_cursor.wait_frames(48)
	# Play the rollout across frames for a few seconds
	await _tour_cursor.click_control(_infer_page._play_btn, 16, 8)
	_infer_page._toggle_play()
	print("TOUR_MARK play ", _tour_frame)
	var played := 0
	while played < 12 and nwait < 40000:
		_tour_last_done = ""
		await _wait_job("inference", 20000)
		played += 1
		nwait += 1
	_infer_page.stop_playback()
	await _wait_idle()
	print("TOUR_MARK playdone ", _tour_frame)
	await _tour_cursor.wait_frames(36)

	# Export tab
	print("TOUR_MARK export ", _tour_frame)
	await _tour_cursor.click_control(_nav_btns[5], 16, 8)
	_select_page(5)
	await _tour_cursor.wait_frames(40)

	print("TOUR_MARK end ", _tour_frame)
	_backend.shutdown()
	get_tree().quit(0)
