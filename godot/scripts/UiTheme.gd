class_name UiTheme
extends RefCounted
## Design tokens (DESIGN.md) and the Theme resource built from them.
## Daylight instrument: white cards on a pale sky, near-black ink, colour reserved for physics.

const BG := Color("#EEF2F5")          # sky ground behind cards; inset fields
const PANEL := Color("#FFFFFF")       # cards
static var ELEVATED := Color("#F3F5F7")  # inset surfaces inside cards (KPI tiles, chips); a dark tint on glass
const BORDER := Color("#E1E6EA")      # hairlines
const ACCENT := Color("#0E1116")      # ink: primary actions, selection, active state
const ACCENT_DIM := Color("#E7EBEF")  # selected row / pressed tint
const INK_SOFT := Color("#2B3038")    # primary hover
const SUCCESS := Color("#13855B")
const WARNING := Color("#A35F00")
const ERROR := Color("#C4352B")
const TEXT := Color("#0E1116")
const TEXT_2 := Color("#4B5562")
const TEXT_3 := Color("#68717D")
const SHADOW := Color(0.06, 0.09, 0.14, 0.07)

# Monochrome first (ink, graphite), then muted colours only when a chart needs more series.
## Phone shell: frosted glass cards over a lit ground (MobileUi.Backdrop). Desktop stays solid.
static var glass_mode := false


static func set_glass(on: bool) -> void:
	glass_mode = on
	ELEVATED = Color(0.06, 0.09, 0.14, 0.05) if on else Color("#F3F5F7")


const SERIES := [Color("#0E1116"), Color("#8A949F"), Color("#2F6BD8"), Color("#D9480F"), Color("#0F8A6A")]


static func box(bg: Color, radius: int = 8, border: Color = Color(0, 0, 0, 0), bw: int = 0, pad: int = 8) -> StyleBoxFlat:
	var s := StyleBoxFlat.new()
	s.bg_color = bg
	s.set_corner_radius_all(radius)
	if bw > 0:
		s.border_color = border
		s.set_border_width_all(bw)
	s.content_margin_left = pad
	s.content_margin_right = pad
	s.content_margin_top = pad * 0.6
	s.content_margin_bottom = pad * 0.6
	s.anti_aliasing = true
	return s


## A floating white card: one soft offset shadow, no border (elevation declared once).
## On the phone shell a white card becomes frosted glass.
static func card(radius: int = 18, pad: int = 0, bg: Color = PANEL) -> StyleBoxFlat:
	if glass_mode and bg == PANEL:
		return MobileUi.glass(radius + 2, pad)
	return solid_card(radius, pad, bg)


## Always-opaque card (menus, dialogs, popups float over content and must stay legible).
static func solid_card(radius: int = 18, pad: int = 0, bg: Color = PANEL) -> StyleBoxFlat:
	var s := box(bg, radius, Color(0, 0, 0, 0), 0, pad)
	s.content_margin_top = pad
	s.content_margin_bottom = pad
	s.shadow_color = SHADOW
	s.shadow_size = 16
	s.shadow_offset = Vector2(0, 4)
	return s


static func _seg_dist(p: Vector2, a: Vector2, b: Vector2) -> float:
	var ab := b - a
	var t := clampf((p - a).dot(ab) / ab.length_squared(), 0.0, 1.0)
	return p.distance_to(a + ab * t)


static func check_icon(checked: bool, px: int) -> ImageTexture:
	var img := Image.create(px, px, false, Image.FORMAT_RGBA8)
	img.fill(Color(0, 0, 0, 0))
	var rad := px * 0.22
	var half := px * 0.5
	for y in px:
		for x in px:
			var p := Vector2(x + 0.5, y + 0.5)
			var q := (p - Vector2(half, half)).abs() - Vector2(half - 1.0 - rad, half - 1.0 - rad)
			var sd := Vector2(maxf(q.x, 0.0), maxf(q.y, 0.0)).length() + minf(maxf(q.x, q.y), 0.0) - rad
			var inside := clampf(0.5 - sd, 0.0, 1.0)
			var c := Color(0, 0, 0, 0)
			if checked:
				c = Color(ACCENT, inside)
				var d := minf(_seg_dist(p, Vector2(px * 0.26, px * 0.52), Vector2(px * 0.43, px * 0.69)),
						_seg_dist(p, Vector2(px * 0.43, px * 0.69), Vector2(px * 0.75, px * 0.33)))
				var mark := clampf(px * 0.09 + 0.5 - d, 0.0, 1.0)
				if mark > 0.0 and inside > 0.0:
					c = Color(ACCENT.lerp(PANEL, mark), inside)
			else:
				var ring := clampf(1.0 - absf(sd + 0.75), 0.0, 1.0)
				c = Color(TEXT_3, ring)
				if sd < -1.25:
					c = Color(PANEL, inside)
			img.set_pixel(x, y, c)
	return ImageTexture.create_from_image(img)


static var _urbanist: FontFile = null


static func _system_fallback() -> Font:
	var f := SystemFont.new()
	f.font_names = PackedStringArray(["Inter", "Roboto", "Noto Sans", "Cantarell", "DejaVu Sans", "sans-serif"])
	f.antialiasing = TextServer.FONT_ANTIALIASING_GRAY
	return f


## Urbanist (OFL, bundled, variable weight) with the system sans as fallback for Greek and math.
static func make_font(weight: int = 400) -> Font:
	if _urbanist == null and ResourceLoader.exists("res://fonts/urbanist-latin.woff2"):
		_urbanist = load("res://fonts/urbanist-latin.woff2")
	if _urbanist == null:
		var sf := _system_fallback() as SystemFont
		sf.font_weight = weight
		return sf
	_urbanist.antialiasing = TextServer.FONT_ANTIALIASING_GRAY
	_urbanist.hinting = TextServer.HINTING_LIGHT
	_urbanist.subpixel_positioning = TextServer.SUBPIXEL_POSITIONING_AUTO
	var v := FontVariation.new()
	v.base_font = _urbanist
	v.variation_opentype = {TextServerManager.get_primary_interface().name_to_tag("wght"): weight}
	v.opentype_features = {TextServerManager.get_primary_interface().name_to_tag("tnum"): 1}
	v.fallbacks = [_system_fallback()]
	return v


static func mono_font() -> Font:
	var f := SystemFont.new()
	f.font_names = PackedStringArray(["JetBrains Mono", "Fira Code", "Roboto Mono", "DejaVu Sans Mono", "monospace"])
	return f


static func build(scale: float = 1.0, touch: bool = false) -> Theme:
	var t := Theme.new()
	t.default_font = make_font(560)
	t.default_font_size = int(14 * scale)
	var bold := make_font(700)
	var medium := make_font(620)
	var none := Color(0, 0, 0, 0)

	# Panels
	t.set_stylebox("panel", "PanelContainer", card(18, 12))
	t.set_stylebox("panel", "Panel", box(PANEL, 18))

	# Labels
	t.set_color("font_color", "Label", TEXT)
	t.set_type_variation("Muted", "Label")
	t.set_color("font_color", "Muted", TEXT_2)
	t.set_font_size("font_size", "Muted", int(13 * scale))
	t.set_type_variation("Caption", "Label")
	t.set_color("font_color", "Caption", TEXT_3)
	t.set_font_size("font_size", "Caption", int(12 * scale))
	t.set_type_variation("SectionTitle", "Label")
	t.set_color("font_color", "SectionTitle", TEXT)
	t.set_font("font", "SectionTitle", bold)
	t.set_font_size("font_size", "SectionTitle", int(15 * scale))
	t.set_type_variation("GroupTitle", "Label")
	t.set_color("font_color", "GroupTitle", TEXT_2)
	t.set_font("font", "GroupTitle", medium)
	t.set_font_size("font_size", "GroupTitle", int(13 * scale))
	t.set_type_variation("Heading", "Label")
	t.set_font("font", "Heading", bold)
	t.set_font_size("font_size", "Heading", int(18 * scale))
	t.set_type_variation("KpiValue", "Label")
	t.set_font("font", "KpiValue", medium)
	t.set_font_size("font_size", "KpiValue", int(24 * scale))
	t.set_color("font_color", "KpiValue", TEXT)

	# Buttons: white pills with a hairline; ink pill for the primary action.
	var bpad := int(14 * scale)
	var pill := int(18 * scale)
	t.set_stylebox("normal", "Button", box(PANEL, pill, BORDER, 1, bpad))
	t.set_stylebox("hover", "Button", box(ELEVATED, pill, Color("#D3D9DF"), 1, bpad))
	t.set_stylebox("pressed", "Button", box(ACCENT, pill, ACCENT, 1, bpad))
	t.set_stylebox("hover_pressed", "Button", box(INK_SOFT, pill, INK_SOFT, 1, bpad))
	t.set_stylebox("disabled", "Button", box(ELEVATED, pill, BORDER, 1, bpad))
	t.set_stylebox("focus", "Button", box(none, pill, ACCENT, 2, bpad))
	t.set_color("font_color", "Button", TEXT)
	t.set_color("font_hover_color", "Button", TEXT)
	t.set_color("font_pressed_color", "Button", PANEL)
	t.set_color("font_hover_pressed_color", "Button", PANEL)
	t.set_color("font_focus_color", "Button", TEXT)
	t.set_color("font_disabled_color", "Button", TEXT_3)
	t.set_font("font", "Button", medium)

	t.set_type_variation("PrimaryButton", "Button")
	t.set_stylebox("normal", "PrimaryButton", box(ACCENT, pill, ACCENT, 1, bpad + 4))
	t.set_stylebox("hover", "PrimaryButton", box(INK_SOFT, pill, INK_SOFT, 1, bpad + 4))
	t.set_stylebox("pressed", "PrimaryButton", box(Color("#000000"), pill, Color("#000000"), 1, bpad + 4))
	t.set_stylebox("disabled", "PrimaryButton", box(Color("#9AA2AC"), pill, Color("#9AA2AC"), 1, bpad + 4))
	t.set_color("font_color", "PrimaryButton", PANEL)
	t.set_color("font_hover_color", "PrimaryButton", PANEL)
	t.set_color("font_pressed_color", "PrimaryButton", PANEL)
	t.set_color("font_focus_color", "PrimaryButton", PANEL)
	t.set_color("font_disabled_color", "PrimaryButton", Color("#F3F5F7"))
	t.set_font("font", "PrimaryButton", bold)

	t.set_type_variation("GhostButton", "Button")
	t.set_stylebox("normal", "GhostButton", box(none, pill, none, 0, bpad))
	t.set_stylebox("hover", "GhostButton", box(ELEVATED, pill, none, 0, bpad))
	t.set_stylebox("pressed", "GhostButton", box(ACCENT, pill, none, 0, bpad))
	t.set_stylebox("hover_pressed", "GhostButton", box(INK_SOFT, pill, none, 0, bpad))
	t.set_stylebox("focus", "GhostButton", box(none, pill, none, 0, bpad))
	t.set_color("font_color", "GhostButton", TEXT_2)
	t.set_stylebox("disabled", "GhostButton", box(none, pill, none, 0, bpad))
	t.set_color("font_disabled_color", "GhostButton", Color("#A9B0B8"))
	t.set_color("font_hover_color", "GhostButton", TEXT)

	# Option buttons / menus
	for k in ["normal", "hover", "pressed", "disabled", "focus"]:
		t.set_stylebox(k, "OptionButton", t.get_stylebox(k, "Button"))
	t.set_stylebox("pressed", "OptionButton", box(ELEVATED, pill, Color("#D3D9DF"), 1, bpad))
	t.set_color("font_color", "OptionButton", TEXT)
	t.set_color("font_pressed_color", "OptionButton", TEXT)
	t.set_color("font_hover_pressed_color", "OptionButton", TEXT)
	t.set_icon("arrow", "OptionButton", chevron_icon(int(12 * scale)))
	t.set_constant("arrow_margin", "OptionButton", int(12 * scale))
	var menu := solid_card(14, 6)
	menu.content_margin_left = 6
	menu.content_margin_right = 6
	t.set_stylebox("panel", "PopupMenu", menu)
	t.set_stylebox("hover", "PopupMenu", box(ELEVATED, 10, none, 0, 8))
	t.set_color("font_color", "PopupMenu", TEXT)
	t.set_color("font_hover_color", "PopupMenu", TEXT)
	t.set_constant("v_separation", "PopupMenu", int(8 * scale))
	t.set_stylebox("panel", "PopupPanel", solid_card(14, 8))

	# Check boxes
	t.set_color("font_color", "CheckBox", TEXT)
	t.set_color("font_hover_color", "CheckBox", TEXT)
	t.set_color("font_pressed_color", "CheckBox", TEXT)
	t.set_color("font_hover_pressed_color", "CheckBox", TEXT)
	t.set_color("font_focus_color", "CheckBox", TEXT)
	t.set_stylebox("normal", "CheckBox", box(none, 10, none, 0, 4))
	t.set_stylebox("hover", "CheckBox", box(ELEVATED, 10, none, 0, 4))
	t.set_stylebox("pressed", "CheckBox", box(none, 10, none, 0, 4))
	t.set_stylebox("hover_pressed", "CheckBox", box(ELEVATED, 10, none, 0, 4))
	t.set_stylebox("focus", "CheckBox", box(none, 10, none, 0, 4))
	t.set_color("font_color", "CheckButton", TEXT)
	var on_icon := check_icon(true, int(18 * scale))
	var off_icon := check_icon(false, int(18 * scale))
	t.set_icon("checked", "CheckBox", on_icon)
	t.set_icon("unchecked", "CheckBox", off_icon)
	t.set_icon("checked_disabled", "CheckBox", on_icon)
	t.set_icon("unchecked_disabled", "CheckBox", off_icon)
	t.set_constant("h_separation", "CheckBox", int(8 * scale))

	# Line edits / spin boxes
	t.set_stylebox("normal", "LineEdit", box(ELEVATED, 12, none, 0, 10))
	t.set_stylebox("focus", "LineEdit", box(none, 12, ACCENT, 2, 10))
	t.set_stylebox("read_only", "LineEdit", box(ELEVATED, 12, none, 0, 10))
	t.set_color("font_color", "LineEdit", TEXT)
	t.set_color("font_placeholder_color", "LineEdit", TEXT_3)
	t.set_color("caret_color", "LineEdit", ACCENT)
	t.set_color("selection_color", "LineEdit", Color("#C9D6E2"))

	# Sliders: hairline track, ink fill, white knob with an ink ring.
	var track := box(BORDER, 3, none, 0, 0)
	track.content_margin_top = 2
	track.content_margin_bottom = 2
	var fill := box(ACCENT, 3, none, 0, 0)
	fill.content_margin_top = 2
	fill.content_margin_bottom = 2
	t.set_stylebox("slider", "HSlider", track)
	t.set_stylebox("grabber_area", "HSlider", fill)
	t.set_stylebox("grabber_area_highlight", "HSlider", fill)
	t.set_icon("grabber", "HSlider", knob_icon(int(18 * scale), false))
	t.set_icon("grabber_highlight", "HSlider", knob_icon(int(18 * scale), true))

	# Progress
	t.set_stylebox("background", "ProgressBar", box(BORDER, 3, none, 0, 0))
	t.set_stylebox("fill", "ProgressBar", box(ACCENT, 3, none, 0, 0))
	t.set_color("font_color", "ProgressBar", none)

	# Tabs: a segmented control. Grey track, the active tab is a raised white pill.
	t.set_stylebox("panel", "TabContainer", box(none, 0, none, 0, 14))
	var track_bg := box(ELEVATED, 16, none, 0, 3)
	track_bg.content_margin_top = 3
	track_bg.content_margin_bottom = 3
	t.set_stylebox("tabbar_background", "TabContainer", track_bg)
	var tpad := int(7 * scale)
	var tab_sel := box(PANEL, 13, none, 0, tpad)
	tab_sel.shadow_color = Color(0.06, 0.09, 0.14, 0.10)
	tab_sel.shadow_size = 4
	tab_sel.shadow_offset = Vector2(0, 1)
	t.set_stylebox("tab_selected", "TabContainer", tab_sel)
	t.set_stylebox("tab_unselected", "TabContainer", box(none, 13, none, 0, tpad))
	t.set_stylebox("tab_hovered", "TabContainer", box(Color("#E9EDF1"), 13, none, 0, tpad))
	t.set_stylebox("tab_focus", "TabContainer", box(none, 13, none, 0, tpad))
	t.set_color("font_selected_color", "TabContainer", TEXT)
	t.set_color("font_unselected_color", "TabContainer", TEXT_3)
	t.set_color("font_hovered_color", "TabContainer", TEXT)
	t.set_font("font", "TabContainer", medium)
	t.set_font_size("font_size", "TabContainer", int(13 * scale))
	t.set_constant("side_margin", "TabContainer", 0)

	# Item lists
	t.set_stylebox("panel", "ItemList", box(ELEVATED, 12, none, 0, 4))
	t.set_stylebox("selected", "ItemList", box(PANEL, 8, BORDER, 1))
	t.set_stylebox("selected_focus", "ItemList", box(PANEL, 8, ACCENT, 1))
	t.set_stylebox("hovered", "ItemList", box(Color("#E9EDF1"), 8))
	t.set_stylebox("focus", "ItemList", box(none, 12))
	t.set_color("font_color", "ItemList", TEXT_2)
	t.set_color("font_selected_color", "ItemList", TEXT)
	t.set_color("font_hovered_color", "ItemList", TEXT)

	# Rich text
	t.set_color("default_color", "RichTextLabel", TEXT_2)
	t.set_color("selection_color", "RichTextLabel", Color("#C9D6E2"))
	t.set_font("normal_font", "RichTextLabel", make_font(560))
	t.set_font("mono_font", "RichTextLabel", mono_font())
	t.set_font("bold_font", "RichTextLabel", bold)

	# Scrollbars (thin)
	var sb := box(none, 3, none, 0, 0)
	sb.content_margin_left = 3
	sb.content_margin_right = 3
	t.set_stylebox("scroll", "VScrollBar", sb)
	t.set_stylebox("grabber", "VScrollBar", box(Color("#D5DBE0"), 3, none, 0, 3))
	t.set_stylebox("grabber_highlight", "VScrollBar", box(Color("#AEB6BF"), 3, none, 0, 3))
	t.set_stylebox("grabber_pressed", "VScrollBar", box(TEXT_3, 3, none, 0, 3))
	t.set_stylebox("scroll", "HScrollBar", sb)
	t.set_stylebox("grabber", "HScrollBar", box(Color("#D5DBE0"), 3, none, 0, 3))

	# Separators
	t.set_constant("separation", "HSeparator", 16)
	t.set_stylebox("separator", "HSeparator", box(BORDER, 0, none, 0, 0))
	t.set_constant("separation", "VSeparator", 10)
	t.set_stylebox("separator", "VSeparator", box(BORDER, 0, none, 0, 0))

	# Dialogs
	# Dialogs: the content viewport is square, so the panel is square white and the rounded
	# card (with its shadow) is the window border, expanded around content and title bar.
	t.set_stylebox("panel", "AcceptDialog", box(PANEL, 0, none, 0, 18))
	var wb := solid_card(20, 0)
	wb.expand_margin_left = 14
	wb.expand_margin_right = 14
	wb.expand_margin_bottom = 14
	wb.expand_margin_top = 44
	t.set_stylebox("embedded_border", "Window", wb)
	t.set_stylebox("embedded_unfocused_border", "Window", wb)
	t.set_constant("title_height", "Window", 36)
	t.set_font_size("title_font_size", "Window", int(16 * scale))
	t.set_icon("close", "Window", close_icon(int(14 * scale)))
	t.set_icon("close_pressed", "Window", close_icon(int(14 * scale)))
	t.set_color("title_color", "Window", TEXT)
	t.set_font("title_font", "Window", bold)

	# Touch: taller hit areas (≈48 dp on a typical phone) and a larger slider knob.
	# Sizes are in dp on the phone shell (MobileUi.apply_density): 48 dp targets, 15 dp body.
	if touch:
		t.default_font_size = int(15 * scale)
		t.set_font_size("font_size", "Muted", int(14 * scale))
		t.set_font_size("font_size", "Caption", int(13 * scale))
		t.set_font_size("font_size", "SectionTitle", int(16 * scale))
		t.set_font_size("font_size", "GroupTitle", int(14 * scale))
		t.set_font_size("font_size", "TabContainer", int(14 * scale))
		for ty in ["Button", "PrimaryButton", "GhostButton", "OptionButton", "CheckBox", "MenuButton"]:
			for st in ["normal", "hover", "pressed", "hover_pressed", "disabled", "focus"]:
				if t.has_stylebox(st, ty):
					var sbt := t.get_stylebox(st, ty).duplicate() as StyleBoxFlat
					sbt.content_margin_top = 14
					sbt.content_margin_bottom = 14
					if ty != "CheckBox":
						sbt.set_corner_radius_all(24)
					t.set_stylebox(st, ty, sbt)
		# A finger leaves no hover: the hover look would stick to the last button tapped.
		if OS.has_feature("android") or OS.has_feature("ios"):
			for ty in ["Button", "PrimaryButton", "GhostButton", "OptionButton", "MenuButton"]:
				if t.has_stylebox("normal", ty):
					t.set_stylebox("hover", ty, t.get_stylebox("normal", ty))
				if t.has_color("font_color", ty):
					t.set_color("font_hover_color", ty, t.get_color("font_color", ty))
				if t.has_stylebox("pressed", ty):
					t.set_stylebox("hover_pressed", ty, t.get_stylebox("pressed", ty))
				t.set_stylebox("focus", ty, StyleBoxEmpty.new())   # no ring left on the last tapped button
		for st in ["normal", "focus", "read_only"]:
			var le := t.get_stylebox(st, "LineEdit").duplicate() as StyleBoxFlat
			le.content_margin_top = 13
			le.content_margin_bottom = 13
			t.set_stylebox(st, "LineEdit", le)
		for st in ["tab_selected", "tab_unselected", "tab_hovered", "tab_focus"]:
			var tb := t.get_stylebox(st, "TabContainer").duplicate() as StyleBoxFlat
			tb.content_margin_top = 11
			tb.content_margin_bottom = 11
			tb.content_margin_left = 14
			tb.content_margin_right = 14
			t.set_stylebox(st, "TabContainer", tb)
		t.set_icon("checked", "CheckBox", check_icon(true, int(22 * scale)))
		t.set_icon("unchecked", "CheckBox", check_icon(false, int(22 * scale)))
		t.set_icon("checked_disabled", "CheckBox", check_icon(true, int(22 * scale)))
		t.set_icon("unchecked_disabled", "CheckBox", check_icon(false, int(22 * scale)))
		t.set_icon("grabber", "HSlider", knob_icon(int(26 * scale), false))
		t.set_icon("grabber_highlight", "HSlider", knob_icon(int(26 * scale), true))
		var thick := box(BORDER, 3, Color(0, 0, 0, 0), 0, 0)
		thick.content_margin_top = 3
		thick.content_margin_bottom = 3
		t.set_stylebox("slider", "HSlider", thick)
		var thick_fill := box(ACCENT, 3, Color(0, 0, 0, 0), 0, 0)
		thick_fill.content_margin_top = 3
		thick_fill.content_margin_bottom = 3
		t.set_stylebox("grabber_area", "HSlider", thick_fill)
		t.set_stylebox("grabber_area_highlight", "HSlider", thick_fill)
		# SpinBox: finger-sized step buttons
		t.set_constant("buttons_width", "SpinBox", int(40 * scale))
		t.set_constant("set_min_buttons_width_from_icons", "SpinBox", 0)
		for st in ["", "_hover", "_pressed", "_disabled"]:
			t.set_icon("up" + st, "SpinBox", step_icon(int(18 * scale), true, st == "_disabled"))
			t.set_icon("down" + st, "SpinBox", step_icon(int(18 * scale), false, st == "_disabled"))
		t.set_constant("v_separation", "PopupMenu", int(14 * scale))
		t.set_font_size("font_size", "PopupMenu", int(16 * scale))
		# Clear, draggable vertical scrollbar on touch screens alongside touch-drag scrolling.
		var vsb := box(Color(0.06, 0.09, 0.14, 0.06), 5, Color(0, 0, 0, 0), 0, 0)
		vsb.content_margin_left = 4
		vsb.content_margin_right = 4
		t.set_stylebox("scroll", "VScrollBar", vsb)
		var vgrab := box(Color("#8A94A0"), 5, Color(0, 0, 0, 0), 0, 0)
		vgrab.content_margin_left = 4
		vgrab.content_margin_right = 4
		t.set_stylebox("grabber", "VScrollBar", vgrab)
		var vgrab_hi := box(Color("#4B5562"), 5, Color(0, 0, 0, 0), 0, 0)
		vgrab_hi.content_margin_left = 4
		vgrab_hi.content_margin_right = 4
		t.set_stylebox("grabber_highlight", "VScrollBar", vgrab_hi)
		var vgrab_pr := box(ACCENT, 5, Color(0, 0, 0, 0), 0, 0)
		vgrab_pr.content_margin_left = 4
		vgrab_pr.content_margin_right = 4
		t.set_stylebox("grabber_pressed", "VScrollBar", vgrab_pr)

	# Tooltips: the ink value pill from the charts.
	t.set_stylebox("panel", "TooltipPanel", box(ACCENT, 10, none, 0, 10))
	t.set_color("font_color", "TooltipLabel", PANEL)
	# MenuButton (Export) looks like a regular pill button.
	for sbn in ["normal", "hover", "pressed", "disabled", "focus", "hover_pressed"]:
		if t.has_stylebox(sbn, "Button"):
			t.set_stylebox(sbn, "MenuButton", t.get_stylebox(sbn, "Button"))
	for c in ["font_color", "font_hover_color", "font_pressed_color", "font_disabled_color", "font_focus_color"]:
		if t.has_color(c, "Button"):
			t.set_color(c, "MenuButton", t.get_color(c, "Button"))
	return t


static func chevron_icon(px: int) -> ImageTexture:
	var img := Image.create(px, px, false, Image.FORMAT_RGBA8)
	img.fill(Color(0, 0, 0, 0))
	var a := Vector2(px * 0.22, px * 0.38)
	var m := Vector2(px * 0.5, px * 0.64)
	var b := Vector2(px * 0.78, px * 0.38)
	for y in px:
		for x in px:
			var p := Vector2(x + 0.5, y + 0.5)
			var d := minf(_seg_dist(p, a, m), _seg_dist(p, m, b))
			var al := clampf(px * 0.075 + 0.5 - d, 0.0, 1.0)
			if al > 0.0:
				img.set_pixel(x, y, Color(TEXT_2, al))
	return ImageTexture.create_from_image(img)


static func step_icon(px: int, up: bool, dim: bool) -> ImageTexture:
	var img := Image.create(px, px, false, Image.FORMAT_RGBA8)
	img.fill(Color(0, 0, 0, 0))
	var y0 := px * (0.62 if up else 0.38)
	var y1 := px * (0.38 if up else 0.62)
	var a := Vector2(px * 0.28, y0)
	var m := Vector2(px * 0.5, y1)
	var b := Vector2(px * 0.72, y0)
	var col := TEXT_3 if dim else TEXT
	for y in px:
		for x in px:
			var p := Vector2(x + 0.5, y + 0.5)
			var d := minf(_seg_dist(p, a, m), _seg_dist(p, m, b))
			var al := clampf(px * 0.07 + 0.5 - d, 0.0, 1.0)
			if al > 0.0:
				img.set_pixel(x, y, Color(col, al))
	return ImageTexture.create_from_image(img)


static func knob_icon(px: int, hot: bool) -> ImageTexture:
	var img := Image.create(px, px, false, Image.FORMAT_RGBA8)
	img.fill(Color(0, 0, 0, 0))
	var r := px * 0.5 - 1.0
	var c := Vector2(px * 0.5, px * 0.5)
	var ring := 2.0 if not hot else 3.0
	for y in px:
		for x in px:
			var d := (Vector2(x + 0.5, y + 0.5) - c).length()
			var cov := clampf(r + 0.5 - d, 0.0, 1.0)
			if cov <= 0.0:
				continue
			var inner := clampf(r - ring + 0.5 - d, 0.0, 1.0)
			img.set_pixel(x, y, Color(ACCENT.lerp(PANEL, inner), cov))
	return ImageTexture.create_from_image(img)


static func close_icon(px: int) -> ImageTexture:
	var img := Image.create(px, px, false, Image.FORMAT_RGBA8)
	img.fill(Color(0, 0, 0, 0))
	for y in px:
		for x in px:
			var p := Vector2(x + 0.5, y + 0.5)
			var d := minf(_seg_dist(p, Vector2(2, 2), Vector2(px - 2, px - 2)), _seg_dist(p, Vector2(px - 2, 2), Vector2(2, px - 2)))
			var al := clampf(1.3 - d, 0.0, 1.0)
			if al > 0.0:
				img.set_pixel(x, y, Color(TEXT_2, al))
	return ImageTexture.create_from_image(img)
