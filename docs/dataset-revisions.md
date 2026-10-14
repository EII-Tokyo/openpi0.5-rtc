# Dataset revisions and Vast training

`LeRobotAlohaDataConfig.revision` is the requested Hugging Face revision (default
`v3.0`). Downloads use commit-isolated Hub snapshots instead of the legacy shared
LeRobot directory. Existing cache files are not deleted.

The web catalog resolves each configured revision into a per-repository commit.
The immutable training plan carries `dataset_revision` and `repos` entries with
`repo`, full `revision` SHA, and sampling `weight`. Old catalogs without
`dataset_revision` must be refreshed before creating a new plan.

The remote runner exports `OPENPI_DATASET_MANIFEST=/path/to/plan.json`. The shared
resolver rejects config/plan revision mismatches and missing repositories. It
uses the frozen SHA without resolving a branch again. No LeRobot constructor
monkey-patch is needed.

After upload and environment setup, the runner executes:

1. `scripts/download_datasets_parallel.py CONFIG --revision-manifest PLAN`
2. `scripts/compute_norm_stats.py --config-name CONFIG --output-dir TASK/runtime-assets/aloha`
3. Training with the same plan and the task-specific normalization assets.

Any preparation failure prevents training. Preparation logs are stored in
`TASK/dataset-prepare.log`. The readiness marker records the plan's repositories
and normalization checksum; training verifies them. Original release assets
remain unchanged. Runtime preparation has a six-hour SSH timeout.

Downloads retain the existing default of eight repository processes and eight
file workers per process. These are configurable concurrency defaults, not a
benchmarked optimum. No Vast instance, full download or paid training job is
started by the offline tests.

Deployment requires the training changes to be committed (the web service uses
`git archive`), the web changes to be released together, and the catalog to be
refreshed. Previously prepared tasks keep old plans and must be recreated.
