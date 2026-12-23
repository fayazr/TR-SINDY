class_name ExportPage
extends Control
## Export & Project Management page:
## Clean grid of FieldForge white cards for all 8 export formats (CSV, HDF5,
## NetCDF, Parquet, JSON metadata, PDF report, Image sequence, MP4 animation),
## plus Project (.trsindy) Save/Load, Save Preset, and Processing History.

signal export_requested(kind: String, is_dir: bool, ext: String)
signal save_project_requested()
signal load_project_requested()
signal save_preset_requested(name: String, desc: String)

var _grid: GridContainer
var _bot_row: BoxContainer
var _export_btns: Array[Button] = []
var _preset_name: LineEdit
var _preset_desc: LineEdit
var _history_view: RichTextLabel
var _status_lbl: Label
var _export_enabled := false
var _busy := false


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

	var root := VBoxContainer.new()
	root.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	root.add_theme_constant_override("separation", 12)
	scroll.add_child(root)

	# --- Export formats grid card ---
	var exp_card := UiKit.make_card(18, 18)
	root.add_child(exp_card)
	var ev := VBoxContainer.new()
	ev.add_theme_constant_override("separation", 12)
	exp_card.add_child(ev)

	var head := BoxContainer.new()
	head.vertical = MobileUi.is_phone()
	var t := UiKit.section_title("Export datasets, reports & animations")
	t.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	head.add_child(t)
	_status_lbl = UiKit.caption_label("Run optical flow to enable exports.")
	if MobileUi.is_phone():   # a saved file's long path must not widen the page
		_status_lbl.autowrap_mode = TextServer.AUTOWRAP_ARBITRARY
	head.add_child(_status_lbl)
	ev.add_child(head)

	_grid = GridContainer.new()
	_grid.columns = 4
	_grid.add_theme_constant_override("h_separation", 10)
	_grid.add_theme_constant_override("v_separation", 10)
	ev.add_child(_grid)

	var specs := [
		["CSV frames", "Per-frame actual & predicted u, v tables", "csv", true, ""],
		["HDF5 archive", "Compressed velocity & metadata (.h5)", "hdf5", false, "*.h5"],
		["NetCDF", "CF-compatible 3D velocity grid (.nc)", "netcdf", false, "*.nc"],
		["Parquet", "Columnar analytics table (.parquet)", "parquet", false, "*.parquet"],
		["JSON metadata", "Config, calibration & SHA-256 provenance", "metadata", false, "*.json"],
		["PDF report", "Summary metrics, error curves & vorticity", "pdf", false, "*.pdf"],
		["Image sequence", "Processed grayscale PNG frames", "images", true, ""],
		["MP4 animation", "Quiver overlay video via FFmpeg", "animation", false, "*.mp4"],
	]

	if OS.has_feature("android"):
		# The APK has no h5py, pyarrow or FFmpeg.
		specs = specs.filter(func(sp: Array) -> bool: return not (sp[2] in ["hdf5", "parquet"]))
		specs[-1] = ["GIF animation", "Quiver overlay as an animated GIF", "animation", false, "*.gif"]

	for sp in specs:
		var tile := UiKit.make_inset(14, 14)
		tile.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		var tv := VBoxContainer.new()
		tv.add_theme_constant_override("separation", 8)
		tile.add_child(tv)
		var nl := Label.new()
		nl.text = sp[0]
		nl.add_theme_font_override("font", UiTheme.make_font(620))
		tv.add_child(nl)
		var dl := UiKit.caption_label(sp[1])
		dl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		dl.size_flags_vertical = Control.SIZE_EXPAND_FILL
		tv.add_child(dl)
		var b := Button.new()
		b.text = "Export…"
		b.disabled = true
		var kind_s: String = sp[2]
		var is_dir: bool = sp[3]
		var ext_s: String = sp[4]
		b.pressed.connect(func() -> void: export_requested.emit(kind_s, is_dir, ext_s))
		tv.add_child(b)
		_export_btns.append(b)
		_grid.add_child(tile)

	# --- Bottom row: Project / Presets + Processing History ---
	_bot_row = BoxContainer.new()
	_bot_row.vertical = false
	_bot_row.add_theme_constant_override("separation", 12)
	root.add_child(_bot_row)

	var proj_card := UiKit.make_card(18, 18)
	proj_card.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_bot_row.add_child(proj_card)
	var pv := VBoxContainer.new()
	pv.add_theme_constant_override("separation", 10)
	proj_card.add_child(pv)
	pv.add_child(UiKit.section_title("Project & parameter presets"))
	var pbtns := HBoxContainer.new()
	pbtns.add_theme_constant_override("separation", 8)
	var save_p := Button.new()
	save_p.text = "Save project (.trsindy)…"
	save_p.theme_type_variation = "PrimaryButton"
	save_p.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	save_p.pressed.connect(func() -> void: save_project_requested.emit())
	pbtns.add_child(save_p)
	var load_p := Button.new()
	load_p.text = "Load project…"
	load_p.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	load_p.pressed.connect(func() -> void: load_project_requested.emit())
	pbtns.add_child(load_p)
	pv.add_child(pbtns)

	pv.add_child(HSeparator.new())
	_preset_name = LineEdit.new()
	_preset_name.placeholder_text = "e.g. vortex-street-stlsq"
	pv.add_child(UiKit.form_row("Preset name", _preset_name))
	_preset_desc = LineEdit.new()
	_preset_desc.placeholder_text = "Short description"
	pv.add_child(UiKit.form_row("Description", _preset_desc))
	var save_pre := Button.new()
	save_pre.text = "Save current config as preset"
	save_pre.pressed.connect(func() -> void:
		var nm := _preset_name.text.strip_edges()
		if nm == "":
			_status_lbl.text = "Enter a preset name first."
			return
		save_preset_requested.emit(nm, _preset_desc.text.strip_edges())
		_preset_name.text = ""
		_preset_desc.text = ""
	)
	pv.add_child(save_pre)

	var hist_card := UiKit.make_card(18, 18)
	hist_card.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_bot_row.add_child(hist_card)
	var hv := VBoxContainer.new()
	hv.add_theme_constant_override("separation", 8)
	hist_card.add_child(hv)
	hv.add_child(UiKit.section_title("Processing history"))
	_history_view = RichTextLabel.new()
	_history_view.selection_enabled = true
	_history_view.custom_minimum_size = Vector2(0, 170)
	_history_view.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_history_view.add_theme_font_override("normal_font", UiTheme.mono_font())
	_history_view.add_theme_font_size_override("normal_font_size", 12)
	_history_view.add_theme_color_override("default_color", UiTheme.TEXT_2)
	_history_view.text = "No processing steps recorded yet."
	hv.add_child(_history_view)


func set_mobile(is_mobile: bool) -> void:
	_grid.columns = (1 if MobileUi.is_phone() else 2) if is_mobile else 4
	_bot_row.vertical = is_mobile


func set_export_enabled(ok: bool) -> void:
	_export_enabled = ok
	_update_export_buttons()
	_status_lbl.text = "Ready to export." if ok else "Run optical flow to enable exports."


func set_busy(busy: bool) -> void:
	_busy = busy
	_update_export_buttons()


func _update_export_buttons() -> void:
	for b in _export_btns:
		b.disabled = _busy or not _export_enabled


func set_status(msg: String) -> void:
	_status_lbl.text = msg


func set_history(entries: Array) -> void:
	if entries.is_empty():
		_history_view.text = "No processing steps recorded yet."
		return
	var lines: Array[String] = []
	for e in entries:
		lines.append("%-18s %-6s %s" % [str(e.get("step", "")), str(e.get("status", "ok")), str(e.get("notes", ""))])
	_history_view.text = "\n".join(lines)
