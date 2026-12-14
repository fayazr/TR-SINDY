class_name UiKit
extends RefCounted
## Shared FieldForge daylight UI builders for Turbulence Realm SINDy.


static func make_card(radius: int = 18, pad: int = 16) -> PanelContainer:
	var pc := PanelContainer.new()
	pc.add_theme_stylebox_override("panel", UiTheme.card(radius, pad))
	return pc


static func make_inset(radius: int = 14, pad: int = 12) -> PanelContainer:
	var pc := PanelContainer.new()
	pc.add_theme_stylebox_override("panel", UiTheme.box(UiTheme.ELEVATED, radius, Color(0, 0, 0, 0), 0, pad))
	return pc


static func section_title(text: String) -> Label:
	var l := Label.new()
	l.text = text
	l.theme_type_variation = "SectionTitle"
	return l


static func muted_label(text: String) -> Label:
	var l := Label.new()
	l.text = text
	l.theme_type_variation = "Muted"
	return l


static func caption_label(text: String) -> Label:
	var l := Label.new()
	l.text = text
	l.theme_type_variation = "Caption"
	return l


## KPI tile matching FieldForge DESIGN.md: inset surface, muted caption,
## large tabular value with whole part in ink and decimals/unit in TEXT_3.
static func make_kpi(title: String, initial_val: String = "—", sub: String = "") -> Dictionary:
	var box := make_inset(14, 12)
	box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	var vb := VBoxContainer.new()
	vb.add_theme_constant_override("separation", 3)
	box.add_child(vb)

	var tl := Label.new()
	tl.text = title
	tl.theme_type_variation = "Caption"
	tl.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	vb.add_child(tl)

	var vl := RichTextLabel.new()
	vl.bbcode_enabled = true
	vl.fit_content = true
	vl.scroll_active = false
	vl.autowrap_mode = TextServer.AUTOWRAP_OFF
	vl.add_theme_font_override("normal_font", UiTheme.make_font(620))
	vl.add_theme_font_size_override("normal_font_size", 22)
	vl.add_theme_color_override("default_color", UiTheme.TEXT)
	vb.add_child(vl)

	var sl := Label.new()
	sl.text = sub
	sl.theme_type_variation = "Caption"
	sl.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	vb.add_child(sl)

	var kpi := {"panel": box, "title": tl, "value": vl, "sub": sl}
	set_kpi_value(kpi, initial_val, "", sub)
	return kpi


static func set_kpi_value(kpi: Dictionary, raw: String, unit: String = "", sub: String = "") -> void:
	var vl: RichTextLabel = kpi["value"]
	var text := raw
	var dot := raw.find(".")
	if dot >= 0:
		var whole := raw.substr(0, dot)
		var frac := raw.substr(dot)
		if unit != "":
			text = "[color=#0E1116]%s[/color][color=#68717D]%s %s[/color]" % [whole, frac, unit]
		else:
			text = "[color=#0E1116]%s[/color][color=#68717D]%s[/color]" % [whole, frac]
	elif unit != "":
		text = "[color=#0E1116]%s[/color] [color=#68717D]%s[/color]" % [raw, unit]
	else:
		text = "[color=#0E1116]%s[/color]" % raw
	vl.text = text
	if sub != "":
		(kpi["sub"] as Label).text = sub


static func form_row(label_text: String, ctrl: Control) -> HBoxContainer:
	var hb := HBoxContainer.new()
	hb.add_theme_constant_override("separation", 10)
	var l := Label.new()
	l.text = label_text
	l.theme_type_variation = "Muted"
	l.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	l.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	hb.add_child(l)
	ctrl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	hb.add_child(ctrl)
	return hb


static func slider_row(label_text: String, lo: float, hi: float, step_val: float, init_val: float, fmt: String = "%.2f") -> Dictionary:
	var vb := VBoxContainer.new()
	vb.add_theme_constant_override("separation", 4)
	var top := HBoxContainer.new()
	var l := Label.new()
	l.text = label_text
	l.theme_type_variation = "Muted"
	l.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	top.add_child(l)
	var v_lbl := Label.new()
	v_lbl.text = fmt % init_val
	v_lbl.add_theme_font_override("font", UiTheme.make_font(620))
	v_lbl.add_theme_color_override("font_color", UiTheme.TEXT)
	top.add_child(v_lbl)
	vb.add_child(top)

	var sl := HSlider.new()
	sl.min_value = lo
	sl.max_value = hi
	sl.step = step_val
	sl.value = init_val
	sl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	sl.value_changed.connect(func(v: float) -> void: v_lbl.text = fmt % v)
	vb.add_child(sl)
	return {"box": vb, "slider": sl, "label": v_lbl}


static func load_texture_from_png(path: String) -> ImageTexture:
	if path == "" or not FileAccess.file_exists(path):
		return null
	var img := Image.load_from_file(path)
	if img == null or img.is_empty():
		return null
	return ImageTexture.create_from_image(img)


static func make_pill_badge(text: String, state: String = "idle") -> PanelContainer:
	var pc := PanelContainer.new()
	var l := Label.new()
	l.text = text
	l.add_theme_font_override("font", UiTheme.make_font(620))
	l.add_theme_font_size_override("font_size", 12)
	pc.add_child(l)
	set_badge_state(pc, text, state)
	return pc


static func set_badge_state(pc: PanelContainer, text: String, state: String) -> void:
	var l: Label = pc.get_child(0)
	l.text = text
	var bg := UiTheme.ELEVATED
	var fg := UiTheme.TEXT_2
	match state:
		"active":
			bg = UiTheme.ACCENT
			fg = UiTheme.PANEL
		"done":
			bg = Color("#E5F4EE")
			fg = UiTheme.SUCCESS
		"warn":
			bg = Color("#FDF1DE")
			fg = UiTheme.WARNING
		"error":
			bg = Color("#FBE8E6")
			fg = UiTheme.ERROR
	var sb := UiTheme.box(bg, 12, Color(0, 0, 0, 0), 0, 10)
	sb.content_margin_top = 4
	sb.content_margin_bottom = 4
	pc.add_theme_stylebox_override("panel", sb)
	l.add_theme_color_override("font_color", fg)
