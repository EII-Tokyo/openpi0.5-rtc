# ALOHA policy rollout recording

With the root Compose file, the **Recording** drawer starts a photo session while the policy is running. Finish & Pause or Home and Save seals the final partial block and closes the session. Use `ALOHA_ROLLOUT_FORMAT=mp4` to select the existing local MP4 recorder.

Host 103 writes `/data/aloha-photo-rollouts`. Each recording has a unique session ID and a batch name. ZIP files hold original-resolution JPEGs (quality 95), a manifest and the JSONL index. The writer seals roughly every 30 seconds without waiting for the upload. A repeated camera frame can reference the same JPEG twice in a block. Each row retains its camera sequence number, ROS header time, receiver monotonic time, age at action dispatch, observed joints, policy action, and arm and gripper commands. The ROS header time is the camera publisher's host timestamp. The action dispatch times describe the software call. An executed step skipped by the bounded recording queue leaves a gap in the step IDs.

The uploader should run every five seconds with the host's systemd user timer. The receiver command and export tool live on Host 200. The uploader verifies the response to an SSH upload and removes its local ZIP only after saving a matching receipt. The receiver validates the byte count, SHA-256, manifest, step index, and ZIP entries before returning its receipt. Confirmed packages live in `/data/eii/aloha-photo-rollouts/<session-id>` on Host 200. Transfers can be retried, including after the final ZIP was published but the acknowledgement was lost. Interrupted local writes have a `.partial` suffix. They are kept out of the upload queue. Host 103 has a systemd timer named `aloha-photo-rollouts-upload.timer`.

For each reviewed bottle episode, use the same inclusive step range for all four cameras and the actions:

```sh
python3 scripts/export_photo_episode.py SOURCE_SESSION OUTPUT_EPISODE FIRST_STEP LAST_STEP
```

Run the export on Host 200 with FFmpeg and FFprobe installed. The exporter rejects a step gap, a missing or stale frame, a resolution change, or a video frame count that differs from the JSONL action index. The four MP4s use the nominal control rate for playback. Keep the JSONL file with the videos for original capture and dispatch timing. The export keeps the source ZIPs and performs no annotation or platform publication.
