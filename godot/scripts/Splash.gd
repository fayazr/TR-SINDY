class_name Splash
extends Control
## Start-up screen: Drishti Vision mark and wordmark on the studio's sky ground,
## an ink hairline that follows real start-up stages, and a smooth lift-and-fade exit.

const TRACK_W := 240.0
const EASE_T := 0.35

var _content: VBoxContainer
var _track: Control
var _status: Label
var _shown := 0.0
var _target := 0.0
var _born := 0.0
var _leaving := false


func _init(scale: float = 1.0) -> void:
	set_anchors_preset(Control.PRESET_FULL_RECT)
	mouse_filter = Control.MOUSE_FILTER_STOP
	var bg := ColorRect.new()
	bg.color = UiTheme.BG
	bg.set_anchors_preset(Control.PRESET_FULL_RECT)
	bg.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(bg)

	var center := CenterContainer.new()
	center.set_anchors_preset(Control.PRESET_FULL_RECT)
	center.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(center)
	_content = VBoxContainer.new()
	_content.alignment = BoxContainer.ALIGNMENT_CENTER
	_content.add_theme_constant_override("separation", 0)
	center.add_child(_content)

	var mark := TextureRect.new()
	if ResourceLoader.exists("res://icon.png"):
		mark.texture = load("res://icon.png")
	mark.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	mark.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	mark.custom_minimum_size = Vector2(64, 64) * scale
	mark.size_flags_horizontal = Control.SIZE_SHRINK_CENTER
	_content.add_child(mark)
	_content.add_child(_gap(22 * scale))

	var word := HBoxContainer.new()
	word.alignment = BoxContainer.ALIGNMENT_CENTER
	word.add_theme_constant_override("separation", int(10 * scale))
	var name_l := Label.new()
	name_l.text = "Drishti"
	name_l.add_theme_font_override("font", UiTheme.make_font(700))
	name_l.add_theme_font_size_override("font_size", int(30 * scale))
	name_l.add_theme_color_override("font_color", UiTheme.TEXT)
	word.add_child(name_l)
	var sub := Label.new()
	sub.text = "Vision"
	sub.add_theme_font_override("font", UiTheme.make_font(400))
	sub.add_theme_font_size_override("font_size", int(30 * scale))
	sub.add_theme_color_override("font_color", UiTheme.TEXT_3)
	word.add_child(sub)
	_content.add_child(word)
	_content.add_child(_gap(34 * scale))

	_track = Control.new()
	_track.custom_minimum_size = Vector2(TRACK_W * scale, 2.0 * scale)
	_track.size_flags_horizontal = Control.SIZE_SHRINK_CENTER
	_track.draw.connect(_draw_track)
	_content.add_child(_track)
	_content.add_child(_gap(14 * scale))

	_status = Label.new()
	_status.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_status.add_theme_font_override("font", UiTheme.make_font(500))
	_status.add_theme_font_size_override("font_size", int(13 * scale))
	_status.add_theme_color_override("font_color", UiTheme.TEXT_3)
	_status.text = "Starting analysis engine"
	_content.add_child(_status)

	var ver := Label.new()
	ver.text = "Version %s" % str(ProjectSettings.get_setting("application/config/version", "3.0.0"))
	ver.add_theme_font_override("font", UiTheme.make_font(500))
	ver.add_theme_font_size_override("font_size", int(11 * scale))
	ver.add_theme_color_override("font_color", UiTheme.TEXT_3)
	ver.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	ver.set_anchors_preset(Control.PRESET_CENTER_BOTTOM)
	ver.offset_top = -40 * scale
	ver.offset_bottom = -22 * scale
	ver.offset_left = -120 * scale
	ver.offset_right = 120 * scale
	add_child(ver)

	_content.modulate.a = 0.0


func _gap(h: float) -> Control:
	var c := Control.new()
	c.custom_minimum_size = Vector2(0, h)
	return c


func _ready() -> void:
	_born = Time.get_ticks_msec() / 1000.0
	var tw := create_tween().set_trans(Tween.TRANS_EXPO).set_ease(Tween.EASE_OUT)
	tw.tween_property(_content, "modulate:a", 1.0, 0.35)


func step(v: float, text: String) -> void:
	if _leaving:
		return
	_target = maxf(_target, clampf(v, 0.0, 1.0))
	if text != "":
		_status.text = text


func _process(delta: float) -> void:
	_shown += (_target - _shown) * (1.0 - exp(-delta / EASE_T * 3.0))
	_track.queue_redraw()


func _draw_track() -> void:
	var w := _track.size.x
	var h := _track.size.y
	_track.draw_rect(Rect2(0, 0, w, h), UiTheme.BORDER)
	_track.draw_rect(Rect2(0, 0, w * _shown, h), UiTheme.ACCENT)


func finish(min_s: float = 0.45) -> void:
	if _leaving:
		return
	_leaving = true
	_target = 1.0
	_status.text = "Ready"
	var wait := maxf(0.08, min_s - (Time.get_ticks_msec() / 1000.0 - _born))
	await get_tree().create_timer(wait).timeout
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	var tw := create_tween().set_parallel(true).set_trans(Tween.TRANS_EXPO).set_ease(Tween.EASE_OUT)
	tw.tween_property(self, "modulate:a", 0.0, 0.35)
	tw.tween_property(_content, "position:y", _content.position.y - 10.0, 0.35)
	await tw.finished
	if get_parent() is CanvasLayer:
		get_parent().queue_free()
	else:
		queue_free()
