"""Train with one JIT call per microbatch and one optimizer update per group."""
import dataclasses
import functools
import logging
import json  # Mirror scalar events without patching W&B or checkpoint handlers.
import os
import platform
import time
from typing import Any

import etils.epath as epath
import flax.nnx as nnx
from flax.training import common_utils
import flax.traverse_util as traverse_util
import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np
import optax
import tqdm_loggable.auto as tqdm
import wandb
from PIL import Image

import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
from openpi.data import dataloaders as _data_loader
from openpi.data import transforms as _transforms
import openpi.training.optimizer as _optimizer
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders


def init_logging():
    """Custom logging format for better readability."""
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers[0].setFormatter(formatter)


def init_wandb(config: _config.TrainConfig, *, resuming: bool, log_code: bool = False, enabled: bool = True):
    if not enabled:
        wandb.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")
    wandb_kwargs = {"entity": config.wandb_entity} if config.wandb_entity is not None else {}
    if resuming:
        run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
        wandb.init(id=run_id, resume="must", project=config.project_name, **wandb_kwargs)
    else:
        wandb.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            project=config.project_name,
            **wandb_kwargs,
        )
        (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)

    if log_code:
        wandb.run.log_code(epath.Path(__file__).parent.parent)


def _load_weights_and_validate(loader: _weight_loaders.WeightLoader, params_shape: at.Params) -> at.Params:
    """Loads and validates the weights. Returns a loaded subset of the weights."""
    loaded_params = loader.load(params_shape)
    at.check_pytree_equality(expected=params_shape, got=loaded_params, check_shapes=True, check_dtypes=True)

    # Remove jax.ShapeDtypeStruct from the loaded params. This makes sure that only the loaded params are returned.
    return traverse_util.unflatten_dict(
        {k: v for k, v in traverse_util.flatten_dict(loaded_params).items() if not isinstance(v, jax.ShapeDtypeStruct)}
    )


@at.typecheck
def init_train_state(
    config: _config.TrainConfig, init_rng: at.KeyArrayLike, mesh: jax.sharding.Mesh, *, resume: bool
) -> tuple[training_utils.TrainState, Any]:
    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)

    def init(rng: at.KeyArrayLike, partial_params: at.Params | None = None) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)
        # initialize the model (and its parameters).
        model = config.model.create(model_rng)

        # Merge the partial params into the model.
        if partial_params is not None:
            graphdef, state = nnx.split(model)
            # This will produce an error if the partial params are not a subset of the state.
            state.replace_by_pure_dict(partial_params)
            model = nnx.merge(graphdef, state)

        params = nnx.state(model)
        # Convert frozen params to bfloat16.
        params = nnx_utils.state_map(params, config.freeze_filter, lambda p: p.replace(p.value.astype(jnp.bfloat16)))

        return training_utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=tx,
            opt_state=tx.init(params.filter(config.trainable_filter)),
            ema_decay=config.ema_decay,
            ema_params=None if config.ema_decay is None else params,
        )

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=True)

    if resume:
        return train_state_shape, state_sharding

    partial_params = _load_weights_and_validate(config.weight_loader, train_state_shape.params.to_pure_dict())
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    # Initialize the train state and mix in the partial params.
    train_state = jax.jit(
        init,
        donate_argnums=(1,),  # donate the partial params buffer.
        in_shardings=replicated_sharding,
        out_shardings=state_sharding,
    )(init_rng, partial_params)

    return train_state, state_sharding


def _timed_next(data_iter):
    start = time.perf_counter()
    batch = next(data_iter)
    return batch, time.perf_counter() - start


def _to_debug_image(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        if image.size and image.min() < 0:
            image = (image + 1.0) / 2.0
        image = np.clip(image, 0.0, 1.0) * 255.0
    return np.asarray(np.clip(image, 0, 255), dtype=np.uint8)


def _dump_debug_observation_before_preprocess(config: _config.TrainConfig, observation: _model.Observation) -> None:
    if config.name != "debug_training_time_rtc_lora":
        return

    output_dir = config.checkpoint_dir / "debug_observation_before_preprocess"
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_lines = []
    host_images = jax.device_get(observation.images)
    for camera_name, camera_images in host_images.items():
        camera_images = np.asarray(camera_images)
        metadata_lines.append(f"{camera_name}: shape={camera_images.shape}, dtype={camera_images.dtype}")
        # Expected shape with memory is [batch, time, height, width, channels]. Without memory it is [batch, h, w, c].
        if camera_images.ndim == 5:
            sample_images = camera_images[0]
        elif camera_images.ndim == 4:
            sample_images = camera_images[:1]
        else:
            raise ValueError(f"Unexpected image shape for {camera_name}: {camera_images.shape}")
        for frame_index, image in enumerate(sample_images):
            path = output_dir / f"{camera_name}_t{frame_index:02d}.png"
            Image.fromarray(_to_debug_image(image)).save(path)
            metadata_lines.append(f"  t{frame_index:02d}: {path}")

    metadata_path = output_dir / "metadata.txt"
    metadata_path.write_text("\n".join(metadata_lines) + "\n")
    logging.info("Wrote debug observation images before preprocess to %s", output_dir)


def main(config: _config.TrainConfig):
    init_logging()
    logging.info(f"Running on: {platform.node()}")

    if config.batch_size % jax.device_count() != 0:
        raise ValueError(
            f"Batch size {config.batch_size} must be divisible by the number of devices {jax.device_count()}."
        )
    if config.gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be >= 1.")

    jax.config.update("jax_compilation_cache_dir", str(epath.Path("~/.cache/jax").expanduser()))

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)

    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir,
        keep_period=config.keep_period,
        overwrite=config.overwrite,
        resume=config.resume,
    )
    init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)

    data_loader = _data_loader.create_data_loader(
        config,
        sharding=data_sharding,
        shuffle=True,
    )

    data_iter = iter(data_loader)
    batch, next_batch_wait_time = _timed_next(data_iter)
    logging.info(f"Initialized data loader:\n{training_utils.array_tree_to_info(batch)}")
    logging.info(
        "Gradient accumulation: microbatch_size=%d, accumulation_steps=%d, effective_batch_size=%d",
        config.batch_size,
        config.gradient_accumulation_steps,
        config.batch_size * config.gradient_accumulation_steps,
    )
    _dump_debug_observation_before_preprocess(config, batch[0])

    # Optional sanity-check image logging. Disabled by default because converting
    # sharded device arrays to host images can trip backend-specific failures and
    # should never block training startup.
    if config.wandb_enabled and os.environ.get("OPENPI_LOG_FIRST_BATCH_IMAGES") == "1":
        def _image_for_logging(img: np.ndarray, index: int) -> np.ndarray:
            sample = np.array(img[index])
            # Temporal frame stacking produces [time, height, width, channels]. Log the most recent frame.
            if sample.ndim == 4:
                sample = sample[-1]
            return sample

        images_to_log = [
            wandb.Image(np.concatenate([_image_for_logging(img, i) for img in batch[0].images.values()], axis=1))
            for i in range(min(5, len(next(iter(batch[0].images.values())))))
        ]
        wandb.log({"camera_views": images_to_log}, step=0)

    train_state, train_state_sharding = init_train_state(config, init_rng, mesh, resume=resuming)
    jax.block_until_ready(train_state)
    logging.info(f"Initialized train state:\n{training_utils.array_tree_to_info(train_state.params)}")

    if resuming:
        train_state = _checkpoints.restore_state(checkpoint_manager, train_state, data_loader)

    from streaming_accumulation import StreamingAccumulator
    logging.info("Gradient accumulation backend: Python loop, one JIT call per microbatch")
    streaming_step = StreamingAccumulator(
        config, train_state_sharding, data_sharding, replicated_sharding,
    )

    start_step = int(train_state.step)
    pbar = tqdm.tqdm(
        range(start_step, config.num_train_steps),
        initial=start_step,
        total=config.num_train_steps,
        dynamic_ncols=True,
    )

    infos = []
    data_wait_times = []
    train_dispatch_times = []
    train_block_times = []
    train_step_times = []
    end_to_end_times = []
    previous_update_finished = None
    for step in pbar:
        with sharding.set_mesh(mesh):
            train_state, info, timing = streaming_step.run(
                train_rng, train_state, batch,
                lambda: _timed_next(data_iter), next_batch_wait_time,
            )
        data_wait_time = timing["data_wait_time"]
        train_dispatch_time = timing["streaming_dispatch_wall_time"]
        train_block_time = timing["train_block_time"]
        train_step_time = timing["streaming_update_wall_time"] + next_batch_wait_time
        finished = time.perf_counter()
        if previous_update_finished is not None:
            end_to_end_times.append(finished - previous_update_finished)
        previous_update_finished = finished
        infos.append(info)
        data_wait_times.append(data_wait_time)
        train_dispatch_times.append(train_dispatch_time)
        train_block_times.append(train_block_time)
        train_step_times.append(train_step_time)
        if step % config.log_interval == 0:
            stacked_infos = common_utils.stack_forest(infos)
            reduced_info = jax.device_get(jax.tree.map(jnp.mean, stacked_infos))
            if "video_loss" in reduced_info:
                weighted_video_loss = config.model.video_flow_weight * float(reduced_info["video_loss"])
                total_loss = float(reduced_info["loss"])
                reduced_info["video_flow_beta_alpha"] = config.model.video_flow_beta_alpha
                reduced_info["video_loss_weighted"] = weighted_video_loss
                reduced_info["video_loss_share"] = weighted_video_loss / total_loss if total_loss else 0.0
            reduced_info["data_wait_time"] = float(np.mean(data_wait_times))
            reduced_info["streaming_dispatch_wall_time"] = float(np.mean(train_dispatch_times))
            reduced_info["train_block_time"] = float(np.mean(train_block_times))
            reduced_info["streaming_update_wall_time"] = float(np.mean(train_step_times))
            if end_to_end_times:
                reduced_info["end_to_end_update_time"] = float(np.mean(end_to_end_times))
            reduced_info["accumulation_unbundled"] = 1
            info_str = ", ".join(f"{k}={v:.4f}" for k, v in reduced_info.items())
            pbar.write(f"Step {step}: {info_str}")
            wandb.log(reduced_info, step=step)
            # Optional platform output paths affect reporting and pause control only.
            metrics_file = os.environ.get("OPENPI_METRICS_FILE")
            if metrics_file:
                with open(metrics_file, "a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"step": step, "values": {key: float(value) for key, value in reduced_info.items()}}) + "\n")
            infos = []
            data_wait_times = []
            train_dispatch_times = []
            train_block_times = []
            train_step_times = []
            end_to_end_times = []
        # A pause saves the completed optimizer update before releasing resources.
        pause_file = os.environ.get("OPENPI_PAUSE_FILE")
        pause_requested = bool(pause_file and os.path.isfile(pause_file))
        if pause_requested:
            _checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)
            checkpoint_manager.wait_until_finished()
            return "PAUSED"
        if step != config.num_train_steps - 1:
            batch, next_batch_wait_time = _timed_next(data_iter)

        if (step % config.save_interval == 0 and step > start_step) or step == config.num_train_steps - 1:
            _checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)

    logging.info("Waiting for checkpoint manager to finish")
    checkpoint_manager.wait_until_finished()
    return "COMPLETED"


if __name__ == "__main__":
    # Load the named TrainConfig directly; never apply hidden launch-time overrides.
    final_state = "FAILED"
    try:
        final_state = main(_config.cli()) or "COMPLETED"
    finally:
        status_file = os.environ.get("OPENPI_STATUS_FILE")
        if status_file:
            with open(status_file + ".next", "w", encoding="utf-8") as stream:
                json.dump({"state": final_state}, stream)
            os.replace(status_file + ".next", status_file)
