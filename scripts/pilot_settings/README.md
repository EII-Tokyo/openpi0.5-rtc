# Pilot settings on the inference host

Tools → Settings stores one set of preferences per host. Only the settings service writes
`~/.config/eii-pilot/settings.json`. Keep the file private and outside Git. The browser reads
the host layout on load and while the dialog is closed. An unsupported control shows
the saved preference disabled. The runtime still selects its own task, policy and cameras.

## Host installation

On 103, install `host/{live_value,pilot_settings,checkpoint_reader,q_replay}.py` together in
`~/twist73-value-monitor-20261221/` with the existing user service and Qwen environment.
Validate with `cd host && python3 -m unittest -v`. Reload that service only while
the diagnostic worker is idle. Keep the Vite proxy same-origin on port 80.
The host polls the running controller's mounted checkpoint and the policy capability.
Value uses the twist scorer only with supported weights and enough GPU memory.
Automatic exposure stores mode only. Manual exposure stores the acknowledged milliseconds.
The monitor reconciles writable RealSense settings on runtime changes and every 30 s.
GoPro high and unsupported camera controls stay disabled. No camera streams are restarted.

## Deployment variants

The standard web source is under `voice_assistant_web/frontend`. Use the corresponding
inference UI checkout for a frozen training tree. The settings service is shared.
For the standalone three- and six-task twist schedulers, the policy loads
`host/pilot_sol_preferences.py` as `openpi.serving.pilot_sol_preferences` after installation.
The existing high-level data mount carries only a projection of Fast and interval plus a
new policy capability marker. No key, model weights, training state or archive payload
is part of this release. A missing or stale capability cannot enable the two controls.

The offline installer `sync.py` expects an operator-reviewed JSON list of inference
roots with a "path" field per entry in `inventory-<host>.json`. It prints a dry run by
default, uses `--apply` to back up and replace changed files and verifies the written bytes.
Only use it for the known Pilot template and compatible legacy toolbars. Review custom UI
diffs first. Do not run against a training checkout. A loaded policy picks up a newly
installed adapter on its next normal start. A policy with the adapter checks settings
before scheduling the next request and preserves the tier of already submitted requests.
The adapter never dispatches a request itself.
