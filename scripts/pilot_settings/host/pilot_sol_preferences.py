"""Only loaded by policies with a periodic Sol scheduler and tier selection."""
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path("/high-level-data/pilot")


def preferences():
    try:
        data = json.loads((ROOT / "sol.json").read_bytes())
        seconds, fast = data["seconds"], data["fast"]
        if type(seconds) in (int, float) and .2 <= seconds <= 60 and type(fast) is bool:
            return float(seconds), "fast" if fast else "default"
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return None


def register(session):
    # Announce a capability only after the actual Sol policy was constructed.
    try:
        model = next((arg.split("=", 1)[1] for arg in sys.argv if arg.startswith("--model-dir=")), None)
        if not model:
            model = sys.argv[sys.argv.index("--model-dir") + 1]
        with tempfile.NamedTemporaryFile("w", dir=ROOT, delete=False) as out:
            json.dump(dict(session=session, model=model), out)
        os.chmod(out.name, 0o644)
        os.replace(out.name, ROOT / "active.json")
    except (OSError, IndexError, ValueError):
        # Non-Pilot deployments retain their normal policy defaults.
        return
