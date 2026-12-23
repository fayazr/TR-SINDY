class_name Backend
extends Node
## Dual-transport (stdio / TCP) JSON-RPC client for the Python TR-SINDy core.
##
## Desktop: spawns ``python -m tr_sindy_app.bridge`` via OS.execute_with_pipe()
## and reads newline-delimited JSON on a background Thread.
## Android (or when TR_BACKEND_TCP=host:port is set): connects via StreamPeerTCP
## (default port 18765), optionally starting the embedded Python singleton TRPython.

signal backend_ready(info: Dictionary)
signal backend_error(message: String)
signal event_received(event: Dictionary)
## Android start-up: seconds spent waiting for the embedded backend.
signal startup_progress(seconds: int)

const DEFAULT_TCP_PORT := 18765
const TCP_RETRY_S := 0.5
const TCP_WAIT_S := 300.0
const TCP_ATTEMPT_S := 3.0  # a single connect attempt stuck "connecting"
const PING_WAIT_S := 60.0

var is_connected_ok := false
var server_info: Dictionary = {}
var last_error := ""

var _mode := "stdio"  # "stdio" | "tcp"
var _pid := -1
var _stdio: FileAccess = null
var _stderr: FileAccess = null
var _reader_thread: Thread = null
var _stderr_thread: Thread = null
var _stop_reader := false

var _tcp: StreamPeerTCP = null
var _tcp_host := "127.0.0.1"
var _tcp_port := DEFAULT_TCP_PORT
var _tcp_buf := ""
var _tcp_retry_timer := 0.0
var _tcp_retries := 0
var _tcp_wait := 0.0       # total time spent waiting for the backend
var _tcp_attempt := 0.0    # time in the current connect attempt
var _tcp_polls := 0        # polls in the current connect attempt
var _ping_wait := 0.0
var _ready_ok := false
var _last_progress := -1

var _mutex := Mutex.new()
var _inbox: Array[String] = []
var _next_id := 1
var _pending: Dictionary = {}  # id -> Callable(result, error)


func start() -> void:
	var tcp_env := OS.get_environment("TR_BACKEND_TCP").strip_edges()
	if OS.has_feature("android") or tcp_env != "":
		_mode = "tcp"
		_start_tcp(tcp_env)
	else:
		_mode = "stdio"
		_start_stdio()


func _exit_tree() -> void:
	shutdown()


func shutdown() -> void:
	_stop_reader = true
	if is_connected_ok:
		_send_raw({"id": _next_id, "method": "shutdown", "params": {}})
	if _tcp != null:
		_tcp.disconnect_from_host()
		_tcp = null
	if _pid > 0:
		OS.kill(_pid)
		_pid = -1
	if _reader_thread != null and _reader_thread.is_started():
		_reader_thread.wait_to_finish()
		_reader_thread = null
	if _stderr_thread != null and _stderr_thread.is_started():
		_stderr_thread.wait_to_finish()
		_stderr_thread = null
	is_connected_ok = false


func call_rpc(method: String, params: Dictionary = {}, cb: Callable = Callable()) -> int:
	var req_id := _next_id
	_next_id += 1
	if cb.is_valid():
		_pending[req_id] = cb
	var ok := _send_raw({"id": req_id, "method": method, "params": params})
	if not ok and cb.is_valid():
		_pending.erase(req_id)
		cb.call({}, {"message": "Backend is not connected.", "type": "ConnectionError"})
	return req_id


func _send_raw(payload: Dictionary) -> bool:
	var line := JSON.stringify(payload) + "\n"
	if _mode == "stdio":
		if _stdio == null:
			return false
		_stdio.store_string(line)
		_stdio.flush()
		return true
	if _tcp == null or _tcp.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		return false
	var err := _tcp.put_data(line.to_utf8_buffer())
	return err == OK


func _resolve_repo_and_python() -> Dictionary:
	var exe_dir := OS.get_executable_path().get_base_dir()
	var is_win := OS.has_feature("windows")
	var bundled_py := exe_dir.path_join("python/python.exe" if is_win else "python/bin/python3")
	var bundled_backend := exe_dir.path_join("backend")

	var repo_root := ProjectSettings.globalize_path("res://..").simplify_path()
	var src_dir := repo_root.path_join("src")
	var pythonpath := ""
	if DirAccess.dir_exists_absolute(bundled_backend):
		pythonpath = bundled_backend
	elif DirAccess.dir_exists_absolute(src_dir):
		pythonpath = src_dir

	var py := OS.get_environment("TR_PYTHON").strip_edges()
	if py != "" and FileAccess.file_exists(py):
		return {"python": py, "pythonpath": pythonpath}
	if FileAccess.file_exists(bundled_py):
		return {"python": bundled_py, "pythonpath": pythonpath}

	var venv_py := repo_root.path_join(".venv/Scripts/python.exe" if is_win else ".venv/bin/python")
	if FileAccess.file_exists(venv_py):
		return {"python": venv_py, "pythonpath": pythonpath}

	return {"python": "python" if is_win else "python3", "pythonpath": pythonpath}


func _start_stdio() -> void:
	var info := _resolve_repo_and_python()
	var py: String = info["python"]
	var pypath: String = info["pythonpath"]
	if pypath != "":
		var cur := OS.get_environment("PYTHONPATH")
		var sep := ";" if OS.has_feature("windows") else ":"
		var joined := pypath if cur == "" else (pypath + sep + cur)
		OS.set_environment("PYTHONPATH", joined)

	var args := PackedStringArray(["-u", "-m", "tr_sindy_app.bridge"])
	var res := OS.execute_with_pipe(py, args, false)
	if res.is_empty() or not res.has("stdio") or res["stdio"] == null:
		last_error = "Failed to launch analysis backend (%s)." % py
		backend_error.emit(last_error)
		return

	_pid = int(res.get("pid", -1))
	_stdio = res["stdio"]
	_stderr = res.get("stderr", null)
	_stop_reader = false
	_reader_thread = Thread.new()
	_reader_thread.start(_stdio_reader_loop)
	if _stderr != null:
		_stderr_thread = Thread.new()
		_stderr_thread.start(_stderr_reader_loop)
	is_connected_ok = true
	_send_ping()


func _stderr_reader_loop() -> void:
	while not _stop_reader and _stderr != null:
		if _stderr.eof_reached():
			break
		var line := _stderr.get_line()
		if line == "":
			OS.delay_msec(10)


func _stdio_reader_loop() -> void:
	while not _stop_reader and _stdio != null:
		if _stdio.eof_reached():
			break
		var line := _stdio.get_line()
		if line != "":
			_mutex.lock()
			_inbox.append(line)
			_mutex.unlock()
		else:
			OS.delay_msec(4)


func _start_tcp(tcp_env: String) -> void:
	_tcp_host = "127.0.0.1"
	_tcp_port = DEFAULT_TCP_PORT
	if tcp_env != "":
		var parts := tcp_env.rsplit(":", true, 1)
		if parts.size() == 2:
			_tcp_host = parts[0]
			_tcp_port = int(parts[1])
		else:
			_tcp_port = int(tcp_env)

	if OS.has_feature("android") and Engine.has_singleton("TRPython"):
		Engine.get_singleton("TRPython").start_backend(_tcp_port)

	_tcp_retries = 0
	_tcp_wait = 0.0
	_ready_ok = false
	_tcp_connect()


## A fresh peer for every attempt: Godot refuses connect_to_host on a peer
## whose previous attempt failed (ERR_ALREADY_IN_USE), which made 3.0.3 and
## the first 3.0.4 build retry forever without ever connecting.
func _tcp_connect() -> void:
	if _tcp != null:
		_tcp.disconnect_from_host()
	_tcp = StreamPeerTCP.new()
	_tcp_attempt = 0.0
	_tcp_polls = 0
	_tcp_retry_timer = 0.0
	is_connected_ok = false
	_tcp_buf = ""
	_tcp.connect_to_host(_tcp_host, _tcp_port)


func _send_ping() -> void:
	call_rpc("ping", {}, func(result: Dictionary, err: Dictionary) -> void:
		if not err.is_empty():
			last_error = str(err.get("message", "Ping failed"))
			backend_error.emit(last_error)
			return
		server_info = result
		is_connected_ok = true
		_ready_ok = true
		print("[Backend] ready after %.1f s" % _tcp_wait)
		backend_ready.emit(result)
	)


func _process(delta: float) -> void:
	if _mode == "tcp" and _tcp != null:
		_poll_tcp(delta)

	var lines: Array[String] = []
	_mutex.lock()
	if not _inbox.is_empty():
		lines = _inbox.duplicate()
		_inbox.clear()
	_mutex.unlock()

	for line in lines:
		_dispatch_line(line)


func _poll_tcp(delta: float) -> void:
	_tcp.poll()
	var st := _tcp.get_status()
	if st == StreamPeerTCP.STATUS_CONNECTED:
		if not is_connected_ok:
			is_connected_ok = true
			_ping_wait = 0.0
			print("[Backend] connected to %s:%d after %.1f s (attempt %d)" % [_tcp_host, _tcp_port, _tcp_wait, _tcp_retries + 1])
			_send_ping()
		elif not _ready_ok:
			_ping_wait += delta
			if _ping_wait > PING_WAIT_S:
				_fail("The analysis backend accepted the connection but did not answer within %d s." % int(PING_WAIT_S))
				return
		var avail := _tcp.get_available_bytes()
		if avail > 0:
			var got := _tcp.get_data(avail)
			if got[0] == OK:
				_tcp_buf += (got[1] as PackedByteArray).get_string_from_utf8()
				while _tcp_buf.contains("\n"):
					var idx := _tcp_buf.find("\n")
					var line := _tcp_buf.substr(0, idx).strip_edges()
					_tcp_buf = _tcp_buf.substr(idx + 1)
					if line != "":
						_dispatch_line(line)
		return
	if _ready_ok:
		return  # connection lost after start-up; requests will report errors
	# Not ready yet: refused, failed, dropped before answering, or stuck connecting.
	_tcp_wait += delta
	_tcp_attempt += delta
	_tcp_polls += 1
	var secs := int(_tcp_wait)
	if secs != _last_progress:
		_last_progress = secs
		startup_progress.emit(secs)
	var crash := _android_backend_error()
	if crash != "":
		_fail("The analysis backend failed to start: %s" % crash)
		return
	if _tcp_wait > TCP_WAIT_S:
		_fail("Could not connect to analysis backend at %s:%d after %d s" % [_tcp_host, _tcp_port, int(TCP_WAIT_S)])
		return
	if st == StreamPeerTCP.STATUS_CONNECTING:
		# Judge by time and by polls: with slow frames one frame can exceed
		# TCP_ATTEMPT_S, and the attempt needs polls to complete.
		if _tcp_attempt < TCP_ATTEMPT_S or _tcp_polls < 5:
			return
	else:
		_tcp_retry_timer += delta
		if _tcp_retry_timer < TCP_RETRY_S:
			return
	_tcp_retries += 1
	if _tcp_retries % 20 == 1:
		print("[Backend] waiting for analysis backend: %.0f s, attempt %d" % [_tcp_wait, _tcp_retries])
	_tcp_connect()


func _fail(msg: String) -> void:
	push_error("[Backend] " + msg)
	last_error = msg
	if _tcp != null:
		_tcp.disconnect_from_host()
	_tcp = null
	backend_error.emit(msg)


func _android_backend_error() -> String:
	if OS.has_feature("android") and Engine.has_singleton("TRPython"):
		# JNI singletons do not report their methods to has_method(); our plugin always has backend_error.
		var v: Variant = Engine.get_singleton("TRPython").call("backend_error")
		if v is String:
			return v
	return ""


func _dispatch_line(line: String) -> void:
	var parsed: Variant = JSON.parse_string(line)
	if not (parsed is Dictionary):
		return
	var msg: Dictionary = parsed
	if msg.has("event"):
		event_received.emit(msg)
		return
	var req_id := int(msg.get("id", -1))
	if _pending.has(req_id):
		var cb: Callable = _pending[req_id]
		_pending.erase(req_id)
		var res: Dictionary = msg.get("result", {}) if msg.get("result") is Dictionary else {}
		var err: Dictionary = msg.get("error", {}) if msg.get("error") is Dictionary else {}
		cb.call(res, err)
