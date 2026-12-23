class_name SettingsDialog
extends AcceptDialog
## Application settings dialog (mmap directory, default optical-flow backend,
## recent-file count, FFmpeg path, auto-save).

signal settings_saved(settings: Dictionary)

var _mmap_edit: LineEdit
var _backend_opt: OptionButton
var _recent_spin: SpinBox
var _ffmpeg_edit: LineEdit
var _autosave_chk: CheckBox


func _init() -> void:
	title = "Settings"
	min_size = Vector2i(340, 340) if MobileUi.is_phone() else Vector2i(480, 340)
	get_ok_button().text = "Save Settings"
	get_ok_button().theme_type_variation = "PrimaryButton"
	add_cancel_button("Cancel")

	var root := VBoxContainer.new()
	root.add_theme_constant_override("separation", 12)
	add_child(root)

	_mmap_edit = LineEdit.new()
	_mmap_edit.placeholder_text = "Default velocity memmap directory"
	root.add_child(UiKit.form_row("Mmap directory", _mmap_edit))

	_backend_opt = OptionButton.new()
	for b in ["farneback", "lucas_kanade", "tvl1", "raft", "pwcnet"]:
		_backend_opt.add_item(b)
	root.add_child(UiKit.form_row("Default backend", _backend_opt))

	_recent_spin = SpinBox.new()
	_recent_spin.min_value = 1
	_recent_spin.max_value = 50
	_recent_spin.value = 10
	root.add_child(UiKit.form_row("Recent files", _recent_spin))

	_ffmpeg_edit = LineEdit.new()
	_ffmpeg_edit.placeholder_text = "Auto-detect (leave empty)"
	root.add_child(UiKit.form_row("FFmpeg path", _ffmpeg_edit))

	_autosave_chk = CheckBox.new()
	_autosave_chk.text = "Enable auto-save & session restore"
	_autosave_chk.button_pressed = true
	root.add_child(_autosave_chk)

	confirmed.connect(_on_confirmed)


func load_from_dict(d: Dictionary, backends: Array = []) -> void:
	_mmap_edit.text = str(d.get("mmap_dir", ""))
	if not backends.is_empty():
		_backend_opt.clear()
		for b in backends:
			_backend_opt.add_item(str(b))
	var def_b := str(d.get("default_backend", "farneback"))
	for i in _backend_opt.item_count:
		if _backend_opt.get_item_text(i) == def_b:
			_backend_opt.select(i)
			break
	_recent_spin.value = int(d.get("recent_count", 10))
	_ffmpeg_edit.text = str(d.get("ffmpeg_path", ""))
	_autosave_chk.button_pressed = bool(d.get("auto_save", true))
	MobileUi.popup_fit(self)


func _on_confirmed() -> void:
	var b := _backend_opt.get_item_text(_backend_opt.selected) if _backend_opt.selected >= 0 else "farneback"
	settings_saved.emit({
		"mmap_dir": _mmap_edit.text.strip_edges(),
		"default_backend": b,
		"recent_count": int(_recent_spin.value),
		"ffmpeg_path": _ffmpeg_edit.text.strip_edges(),
		"auto_save": _autosave_chk.button_pressed,
	})
