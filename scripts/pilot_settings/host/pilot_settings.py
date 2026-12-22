"""Host-scoped Pilot preferences. No control, motion or paid request entry points."""
import json
import logging
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from datetime import datetime
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import checkpoint_reader as discovery

STORE = Path.home() / ".config/eii-pilot/settings.json"
BRIDGE = Path.home() / "high-level-datasets/pilot"
VALUE = Path(__file__).with_name("value-settings.json")
LOCK = threading.RLock()
ROUTE = "/api/value-monitor/settings"
CAMERAS = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")
DEFAULT = dict(fast=True, seconds=1.0, value_enabled=False, value_ms=200, layout="quad", exposure={})
CAPS = {}
FAILED = None


def read(path):
    try:
        data = json.loads(path.read_bytes())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save(path, data, mode=0o600):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(data, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.chmod(f.name, mode)
        os.replace(f.name, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        Path(f.name).unlink(missing_ok=True)


def validate(k, v):
    if k in ("fast", "value_enabled") and type(v) is bool:
        return
    if k == "seconds" and type(v) in (int, float) and .2 <= v <= 60:
        return
    if k == "value_ms" and type(v) is int and 200 <= v <= 60000:
        return
    if k == "layout" and v in ("quad", "focus"):
        return
    raise ValueError(k)


def config():
    if not STORE.exists():
        data = DEFAULT.copy()
        old = read(VALUE)
        for key in ("value_enabled", "value_ms"):
            if key in old:
                validate(key, old[key])
                data[key] = old[key]
        save(STORE, data)
    data = read(STORE)
    if not isinstance(data.get("exposure"), dict):
        raise OSError("Cannot read exposure preferences")
    for key in DEFAULT.keys() - {"exposure"}:
        validate(key, data.get(key))
    return data


def service(c):
    return (c["Config"].get("Labels") or {}).get("com.docker.compose.service")


def mount(c, dest):
    return next((Path(m["Source"]) for m in c["Mounts"] if m["Destination"] == dest), None)


def discover(containers):
    checkpoint = discovery.active_checkpoint(containers)
    if not checkpoint:
        return {}
    model = checkpoint["path"]
    name = model.lower()
    controller = next(c for c in containers if discovery.controller_command(c))
    args = discovery.controller_command(controller)
    insert = "insert" in name or any("insert_only" in s for s in args)
    topic = next((e.partition("=")[2] for e in controller["Config"].get("Env", [])
                  if e.startswith("ALOHA_CAMERA_HIGH_TOPIC=")), "")
    gopro = "gopro" in topic.lower() or insert or any("gopro" in s.lower() for s in args)
    result = dict(model=model, runtime=controller["Id"], gopro=gopro,
                  twist=("twist" in name or "unscrew" in name) and not insert)
    policies = [c for c in containers if service(c) == "openpi_server"
                and discovery.model_arg(c["Config"].get("Cmd") or []) == model
                and mount(c, "/high-level-data") == BRIDGE.parent]
    if len(policies) != 1:
        return result
    policy = policies[0]
    started = datetime.fromisoformat(policy["State"]["StartedAt"][:26] + "+00:00").timestamp()
    marker = BRIDGE / "active.json"
    contract = read(marker)
    if (contract.get("model") == model and contract.get("session")
            and marker.stat().st_mtime >= started):
        result["session"] = contract["session"]
    # Bridge the already-running pre-upgrade policy without restarting it.
    web_state = mount(policy, "/pilot-web-state")
    if web_state:
        path = web_state / "binary-sol.json"
        old = read(path)
        if (old.get("live_sol_settings") is True and old.get("archive_session")
                and str(old.get("checkpoint_step")) == checkpoint["step"]
                and path.stat().st_mtime >= started):
            if not result.get("session"):
                source = BRIDGE.parent / "sessions/.twist31-cam3-224-10000-sol.json"
                if (read(source).get("archive_session") == old["archive_session"]
                        and source.stat().st_mtime >= started and "31repo" in name):
                    result["session"] = old["archive_session"]
            if result.get("session") == old["archive_session"]:
                result["compat"] = path
    return result


def mirror(data):
    public = {k: data[k] for k in ("fast", "seconds")}
    if read(BRIDGE / "sol.json") != public:
        save(BRIDGE / "sol.json", public, 0o644)
    if CAPS.get("compat"):
        path = CAPS["compat"]
        old = read(path)
        fields = dict(service_tier="fast" if data["fast"] else "default",
                      request_interval_seconds=data["seconds"])
        if old.get("archive_session") == CAPS["session"] and old != {**old, **fields}:
            save(path, {**old, **fields}, 0o644)


def camera_api(change=None):
    url = "http://127.0.0.1:8011/api/cameras/exposure"
    req = Request(url, method="GET" if change is None else "PUT",
                  data=None if change is None else json.dumps(change).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=5) as f:
        return json.load(f)["cameras"]


def exposure_target(camera):
    return {"auto_exposure": True} if camera["auto_exposure"] else {"exposure_ms": camera["exposure_ms"]}


def check_camera(name, camera, patch):
    if not CAPS.get("runtime") or (name == "cam_high" and CAPS.get("gopro")):
        raise RuntimeError("Camera unavailable")
    if set(patch) == {"auto_exposure"} and type(patch["auto_exposure"]) is bool:
        if not camera.get("auto_exposure_writable"):
            raise RuntimeError("Read-only camera")
    elif set(patch) == {"exposure_ms"} and type(patch["exposure_ms"]) in (float, int):
        if not camera.get("writable") or not camera["min_ms"] <= patch["exposure_ms"] <= camera["max_ms"]:
            raise RuntimeError("Exposure unavailable")
    else:
        raise ValueError("Invalid camera settings")


def exposure_change(data, change):
    if not isinstance(change, dict) or change.get("camera") not in (*CAMERAS, "all"):
        raise ValueError("Invalid camera")
    target = change["camera"]
    names = CAMERAS if target == "all" else (target,)
    patch = {k: v for k, v in change.items() if k != "camera"}
    before = camera_api()
    for name in names:
        check_camera(name, before.get(name, {}), patch)
    after = camera_api(change)
    try:
        data["exposure"].update({name: exposure_target(after[name]) for name in names})
        save(STORE, data)
    except Exception:
        for name in names:
            camera_api(dict(camera=name, **exposure_target(before[name])))
        raise
    return after


def restore_exposure():
    # Snapshot before acquiring the preference lock. Never replay a stale slider value.
    with LOCK:
        runtime = CAPS.get("runtime")
        if not runtime:
            return
        expected = config()["exposure"]
    actual = camera_api()
    with LOCK:
        data = config()
        if runtime != CAPS.get("runtime") or data["exposure"] != expected:
            return
        for name in CAMERAS:
            if name not in actual or (CAPS.get("gopro") and name == "cam_high"):
                continue
            now = exposure_target(actual[name])
            saved = expected.get(name)
            if saved is None:
                data["exposure"][name] = now
            elif saved != now:
                try:
                    check_camera(name, actual[name], saved)
                    camera_api(dict(camera=name, **saved))
                except (ValueError, RuntimeError, OSError):
                    logging.warning("Cannot restore %s exposure", name)
        if data["exposure"] != expected:
            save(STORE, data)


def value_available(monitor):
    if not CAPS.get("twist") or not CAPS.get("value_model"):
        return False
    return monitor.enabled.is_set() or CAPS.get("gpu_ready", False)


def apply_value(monitor, data):
    enabled = data["value_enabled"] and value_available(monitor) and FAILED != CAPS.get("runtime")
    if monitor.interval_ms != data["value_ms"] or enabled != monitor.enabled.is_set():
        monitor.interval_ms = data["value_ms"]
        (monitor.enabled.set if enabled else monitor.enabled.clear)()
        monitor.wake.set()


def failed(monitor):
    global FAILED
    with LOCK:
        FAILED = CAPS.get("runtime")
        monitor.enabled.clear()


def reconcile(monitor, weights):
    global CAPS
    try:
        caps = discover(discovery.running_containers())
        caps["value_model"] = weights.is_file()
        if caps.get("twist") and not monitor.enabled.is_set():
            try:
                caps["gpu_ready"] = gpu_ready()
            except (ValueError, subprocess.SubprocessError, OSError):
                caps["gpu_ready"] = False
    except Exception:
        logging.exception("Pilot capability discovery failed")
        caps = {}
    with LOCK:
        changed = CAPS.get("runtime") != caps.get("runtime") or CAPS.get("gopro") != caps.get("gopro")
        CAPS = caps
        data = config()
        mirror(data)
        apply_value(monitor, data)
        return changed


def gpu_ready():
    free = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.free",
                                    "--format=csv,noheader,nounits"], timeout=3, text=True)
    return int(free.strip()) >= 21 * 1024


def watch(monitor, weights):
    refresh = 0
    while True:
        try:
            if reconcile(monitor, weights) or time.monotonic() >= refresh:
                refresh = time.monotonic() + 30
                restore_exposure()
        except Exception:
            logging.exception("Pilot preferences reconciliation failed")
        time.sleep(4)


def snapshot(monitor):
    with LOCK:
        data = config()
        return {**data, "session": CAPS.get("session"), "sol_writable": bool(CAPS.get("session")),
                "value_writable": value_available(monitor), "value_active": monitor.enabled.is_set(),
                "value_status": monitor.state, "exposure_writable": bool(CAPS.get("runtime")),
                "high_writable": bool(CAPS.get("runtime")) and not CAPS.get("gopro")}


def update(monitor, patch):
    global FAILED
    if not isinstance(patch, dict) or len(patch.keys() - {"session"}) != 1:
        raise ValueError()
    key, = patch.keys() - {"session"}
    with LOCK:
        data = config()
        if key == "exposure":
            return {"cameras": exposure_change(data, patch[key])}
        validate(key, patch[key])
        if key in ("fast", "seconds"):
            if not CAPS.get("session") or CAPS["session"] != patch.get("session"):
                raise RuntimeError("Policy changed")
        elif key.startswith("value_"):
            if not value_available(monitor):
                raise RuntimeError("Value unavailable")
            FAILED = None
        data[key] = patch[key]
        save(STORE, data)
        mirror(data)
        apply_value(monitor, data)
        return snapshot(monitor)


def put(handler, monitor):
    origin = urlsplit(handler.headers.get("Origin", ""))
    if (handler.path != ROUTE or origin.scheme not in ("http","https") or not origin.netloc
            or origin.netloc != handler.headers.get("Host") or handler.headers.get("X-Pilot-Settings") != "1"
            or handler.headers.get_content_type() != "application/json"):
        handler.send_error(403)
        return
    try:
        size = int(handler.headers.get("Content-Length", "0"))
        if not 0 < size <= 512:
            raise ValueError()
        patch = json.loads(handler.rfile.read(size))
        # Recheck the controller at write time, not just on the background timer.
        if isinstance(patch, dict) and set(patch) != {"layout"}:
            current = discover(discovery.running_containers())
            if any(current.get(k) != CAPS.get(k) for k in ("runtime", "session", "gopro")):
                raise RuntimeError("Runtime changed")
        body = json.dumps(update(monitor, patch)).encode()
    except (ValueError, TypeError):
        handler.send_error(400)
        return
    except RuntimeError:
        handler.send_error(409)
        return
    except (OSError, subprocess.SubprocessError):
        handler.send_error(503)
        return
    handler.send_response(200)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)
