"""Read the current controller checkpoint using the active-checkpoint publisher contract."""
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess


def running_containers():
    ids = subprocess.check_output(["docker", "ps", "-q"], text=True, timeout=4).split()
    if not ids:
        return []
    result = subprocess.run(["docker", "inspect", *ids], text=True, capture_output=True, timeout=4)
    # A container may disappear between ps and inspect during a normal model change.
    return [item for item in json.loads(result.stdout) if item["State"]["Running"]]


def model_arg(command):
    for index, arg in enumerate(command):
        if arg.startswith("--model-dir="):
            return arg.split("=", 1)[1]
        if arg == "--model-dir" and index + 1 < len(command):
            return command[index + 1]
    return None


def controller_command(container):
    config = container["Config"]
    labels = config.get("Labels") or {}
    service = labels.get("com.docker.compose.service", "")
    if labels.get("com.docker.compose.oneoff", "").casefold() == "true":
        return None
    legacy_service = service == "runtime" or service.endswith("_runtime")
    for argument in config.get("Cmd") or []:
        if "run_aloha_real.py" not in argument and not (
            legacy_service and any(name in argument for name in ("runtime.py", "examples/aloha_real/main.py"))
        ):
            continue
        try:
            command = [argument] if " " not in argument else shlex.split(argument)
        except ValueError:
            continue
        if any(PurePosixPath(part).name == "run_aloha_real.py" or (
            legacy_service and (part.endswith("/examples/aloha_real/main.py") or part.endswith("/runtime.py"))
        ) for part in command):
            return command if len(command) > 1 else config["Cmd"]
    return None


def mapped_checkpoint(container, model_dir):
    path = PurePosixPath(model_dir)
    if not path.is_absolute():
        path = PurePosixPath(container["Config"].get("WorkingDir") or "/") / path
    mounts = sorted(container["Mounts"], key=lambda item: len(item["Destination"]), reverse=True)
    for mount in mounts:
        destination = PurePosixPath(mount["Destination"])
        if path.is_relative_to(destination):
            return Path(mount["Source"]) / path.relative_to(destination)
    return None


def active_checkpoint(containers):
    controllers = [item for item in containers if controller_command(item)]
    if len(controllers) != 1:
        return None
    container = controllers[0]
    model_dir = model_arg(controller_command(container))
    if not model_dir:
        return None
    checkpoint = mapped_checkpoint(container, model_dir)
    if checkpoint is None:
        return None
    trained = (checkpoint / "params").is_dir()
    exported = (checkpoint / "model.safetensors").is_file()
    if not (trained or exported):
        return None
    path = PurePosixPath(model_dir)
    model = path.parent.parent.name if len(path.parts) > 3 else ""
    run = path.parent.name if len(path.parts) > 2 else ""
    if run == "checkpoints":
        run = ""
    return {"model": model, "run": run, "step": path.name, "path": model_dir}
