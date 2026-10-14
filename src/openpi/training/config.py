"""See _CONFIGS for the list of available configs."""

import dataclasses
import difflib
import pathlib
from typing import Any, Literal, TypeAlias

import flax.nnx as nnx
import tyro

import openpi.models.model as _model
import openpi.models.pi0_config as pi0_config
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
from openpi.data import transforms as _transforms

Filter: TypeAlias = nnx.filterlib.Filter

_TROSSEN_RESET_POSE = {"reset_pose": [0, -1.5, 1.5, 0, 0, 0]}
_PI05_BASE_PARAMS = "gs://openpi-assets/checkpoints/pi05_base/params"

@dataclasses.dataclass(frozen=True)
class LeRobotAlohaDataConfig:
    repo_ids: list[str]
    transform_pipeline: _transforms.AlohaTransformPipeline
    revision: str = "v3.0"


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    name: tyro.conf.Suppress[str]
    project_name: str = "openpi"
    exp_name: str = tyro.MISSING
    model: _model.BaseModelConfig = dataclasses.field(default_factory=pi0_config.Pi0Config)
    weight_loader: weight_loaders.WeightLoader = dataclasses.field(default_factory=weight_loaders.NoOpWeightLoader)
    lr_schedule: _optimizer.LRScheduleConfig = dataclasses.field(default_factory=_optimizer.CosineDecaySchedule)
    optimizer: _optimizer.OptimizerConfig = dataclasses.field(default_factory=_optimizer.AdamW)
    ema_decay: float | None = 0.99
    freeze_filter: tyro.conf.Suppress[Filter] = dataclasses.field(default_factory=nnx.Nothing)
    data: LeRobotAlohaDataConfig = tyro.MISSING
    checkpoint_base_dir: str = "./checkpoints"
    seed: int = 42
    batch_size: int = 32
    gradient_accumulation_steps: int = 1
    num_workers: int = 2
    num_train_steps: int = 30_000
    log_interval: int = 100
    save_interval: int = 1000
    keep_period: int | None = 5000
    overwrite: bool = False
    resume: bool = False
    wandb_enabled: bool = True
    policy_metadata: dict[str, Any] | None = None
    fsdp_devices: int = 1

    @property
    def checkpoint_dir(self) -> pathlib.Path:
        if not self.exp_name:
            raise ValueError("--exp_name must be set")
        return (pathlib.Path(self.checkpoint_base_dir) / self.name / self.exp_name).resolve()

    @property
    def trainable_filter(self) -> nnx.filterlib.Filter:
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter))

def _make_twist_train_config(
    name: str,
    *,
    repo_ids: list[str],
    lora: bool,
    batch_size: int,
    num_workers: int,
    fsdp_devices: int = 1,
    include_low: bool = True,
    use_good_bad_action_prompt: bool = True,
    gradient_accumulation_steps: int = 1,
    image_resolution: tuple[int, int] = (224, 224),
    max_token_len: int | None = None,
    video_memory_num_frames: int = 1,
    video_memory_stride_seconds: float = 1.0,
    training_time_rtc: bool = False,
    rtc_max_delay: int = 10,
    assets: _transforms.AssetsConfig = tyro.MISSING,
    exp_name: str = tyro.MISSING,
    checkpoint_base_dir: str = "./checkpoints",
    wandb_enabled: bool = True,
    overwrite: bool = False,
    resume: bool = False,
    num_train_steps: int = 40_000,
    save_interval: int = 1000,
    keep_period: int | None = 5000,
) -> TrainConfig:
    if lora:
        model = pi0_config.Pi0Config(
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            image_resolution=image_resolution,
            max_token_len=max_token_len,
            training_time_rtc=training_time_rtc,
            rtc_max_delay=rtc_max_delay,
        )
        freeze_filter = pi0_config.Pi0Config(
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ).get_freeze_filter()
        ema_decay = None
    else:
        model = pi0_config.Pi0Config(
            image_resolution=image_resolution,
            max_token_len=max_token_len,
            training_time_rtc=training_time_rtc,
            rtc_max_delay=rtc_max_delay,
        )
        freeze_filter = nnx.Nothing()
        ema_decay = 0.99

    return TrainConfig(
        name=name,
        exp_name=exp_name,
        model=model,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=2.5e-5,
            decay_steps=40_000,
            decay_lr=2.5e-6,
        ),
        log_interval=10,
        data=LeRobotAlohaDataConfig(
            repo_ids=repo_ids,
            transform_pipeline=_transforms.AlohaTransformPipeline(
                include_low=include_low,
                use_good_bad_action_prompt=use_good_bad_action_prompt,
                image_resolution=model.image_resolution,
                max_token_len=model.max_token_len,
                discrete_state_input=model.discrete_state_input,
                assets=assets,
                use_quantile_norm=True,
                video_memory_num_frames=video_memory_num_frames,
                video_memory_stride_seconds=video_memory_stride_seconds,
                adapt_to_pi=True,
                use_delta_joint_actions=True,
                action_dim=model.action_dim,
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_PI05_BASE_PARAMS),
        freeze_filter=freeze_filter,
        ema_decay=ema_decay,
        save_interval=save_interval,
        keep_period=keep_period,
        num_train_steps=num_train_steps,
        batch_size=batch_size,
        num_workers=num_workers,
        fsdp_devices=fsdp_devices,
        gradient_accumulation_steps=gradient_accumulation_steps,
        checkpoint_base_dir=checkpoint_base_dir,
        wandb_enabled=wandb_enabled,
        overwrite=overwrite,
        resume=resume,
    )


_CONFIGS = [
    _make_twist_train_config(
        "eii_data_system_without_rinse_cam3_fullft_h200_41repo",
        repo_ids=[
            "lyl472324464/2025-09-15-twist-one-bottle-no-box-in-the-front-without-rinse",
            "lyl472324464/2025-11-06-twist-many-bottles-without-rinse",
            "lyl472324464/2025-11-14-twist-two-bottles",
            "lyl472324464/2025-11-18-twist-two-bottles",
            "lyl472324464/2025-11-26-twist-two-bottles",
            "lyl472324464/2025-12-10-twist-one-bottle",
            "lyl472324464/2025-12-23-twist-one-bottle",
            "lyl472324464/2026-01-20-twist-one-bottle",
            "lyl472324464/2026-01-28-twist-many-bottle",
            "lyl472324464/2026-02-03-no-cap-and-direction-without-rinse",
            "lyl472324464/2026-03-04-one-direction-lerobot-without-rinse",
            "lyl472324464/2026-03-05-two-direction-lerobot-without-rinse",
            "lyl472324464/2026-03-12-one-havent-cap",
            "lyl472324464/2026-03-12-one-havent-cap-direction",
            "lyl472324464/2026-04-21_direction-lerobot-without-rinse",
            "lyl472324464/2026-04-21_direction_2-lerobot-without-rinse",
            "lyl472324464/2026-04-21_direction_haven-t_cap-lerobot-without-rinse",
            "lyl472324464/2026-04-21_direction_havent_cap_water-lerobot-without-rinse",
            "lyl472324464/2026-04-23_direction_have_cap_water-lerobot-without-rinse",
            "lyl472324464/2026-04-23_direction_havent_cap_water-lerobot-without-rinse",
            "lyl472324464/2026-04-27_direction_have_cap_water2-lerobot-without-rinse",
            "lyl472324464/2026-04-27direction_have_cap_water-lerobot-without-rinse",
            "lyl472324464/2026-04-28_direction_have_cap_water-lerobot-without-rinse",
            "lyl472324464/2026-04-28_direction_have_cap_water2-lerobot-without-rinse",
            "lyl472324464/2026-05-01_turn_over-without-rinse",
            "lyl472324464/2026-05-03_turn_over-without-rinse",
            "lyl472324464/2026-05-04_direction-lerobot-without-rinse",
            "lyl472324464/2026-05-04_direction-twist-water-lerobot-without-rinse",
            "lyl472324464/2026-05-04_turn_over-without-rinse",
            "lyl472324464/2026-05-05_direction-water-lerobot-without-rinse",
            "lyl472324464/2026-05-11_cap-lerobot-without-rinse",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse",
            "lyl472324464/2026-05-11_twist-lerobot-without-rinse",
            "lyl472324464/2026-05-12_twist-lerobot-without-rinse",
            "lyl472324464/2026-05-12_twist2-lerobot-without-rinse",
            "lyl472324464/2026.03.12_one_have_cap-lerobot-without-rinse",
            "lyl472324464/2026.03.12_one_have_cap_direction-lerobot-without-rinse",
            "lyl472324464/2026.03.12_two_have_all_left-lerobot-without-rinse",
            "lyl472324464/2026.03.12_two_have_cap_all_right-lerobot-without-rinse",
            "lyl472324464/2026.03.12_two_have_cap_one_right-lerobot-without-rinse",
            "lyl472324464/2026.03.16_twist_many-lerobot-without-rinse",
        ],
        lora=False,
        batch_size=256,
        num_workers=128,
        fsdp_devices=8,
        include_low=False,
        use_good_bad_action_prompt=False,
        gradient_accumulation_steps=1,
        exp_name="no_rinse_cam3_fullft_41repo_bs256_nw128_fsdp8_20260513",
        checkpoint_base_dir="/workspace/openpi0.5-rtc/checkpoints",
        wandb_enabled=True,
        overwrite=True,
        resume=False,
        # 2026-05-13 setup for the 41-repo production run. Matches the
        # 36-repo H200 full fine-tune shape: 3 cameras, no temporal memory,
        # full fine-tune, fsdp=8, bs=256, nw=128, 40k steps.
        assets=_transforms.AssetsConfig(
            assets_dir="assets/eii_data_system_without_rinse_cam3_fullft_h200_41repo",
            asset_id="trossen",
        ),
    ),
    _make_twist_train_config(
        "eii_data_system_without_rinse_cam3_fullft_h200_return_home_29repo",
        repo_ids=[
            "lyl472324464/2025-09-15-twist-one-bottle-no-box-in-the-front-without-rinse-merged-adjust-pickup",
            "lyl472324464/2025-12-10-twist-one-bottle-merged-adjust-pickup",
            "lyl472324464/2025-12-23-twist-one-bottle-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-01-20-twist-one-bottle-merged-adjust-pickup",
            "lyl472324464/2026-02-03-no-cap-and-direction-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-03-04-one-direction-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026.03.12_one_have_cap-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026.03.12_one_have_cap_direction-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-03-12-one-havent-cap-merged-adjust-pickup",
            "lyl472324464/2026-03-12-one-havent-cap-direction-merged-adjust-pickup",
            "lyl472324464/2026-04-21_direction-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-04-21_direction_2-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-04-21_direction_haven-t_cap-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-04-21_direction_havent_cap_water-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-04-23_direction_havent_cap_water-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-04-28_direction_have_cap_water-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-04-28_direction_have_cap_water2-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_cap-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_twist-lerobot-truncated-return-home-exp-truncated-return-home-20260520-095140",
            "lyl472324464/2026-05-12_twist-lerobot-truncated-return-home-exp-truncated-return-home-20260520-095140",
            "lyl472324464/2026-05-12_twist2-lerobot-truncated-return-home-exp-truncated-return-home-20260520-095140",
            "lyl472324464/2026-05-04_turn_over-without-rinse",
            "lyl472324464/2026-05-03_turn_over-without-rinse",
            "lyl472324464/2026-05-01_turn_over-without-rinse",
            "lyl472324464/2026-05-04_turn_over-without-rinse",
            "lyl472324464/2026-05-04_turn_over-without-rinse",
            "lyl472324464/2026-05-04_turn_over-without-rinse",
            "lyl472324464/2026-05-04_turn_over-without-rinse",
            "lyl472324464/2026-05-03_turn_over-without-rinse",
            "lyl472324464/2026-05-03_turn_over-without-rinse",
            "lyl472324464/2026-05-03_turn_over-without-rinse",
            "lyl472324464/2026-05-03_turn_over-without-rinse",
            "lyl472324464/2026-05-01_turn_over-without-rinse",
            "lyl472324464/2026-05-01_turn_over-without-rinse",
            "lyl472324464/2026-05-01_turn_over-without-rinse",
            "lyl472324464/2026-05-01_turn_over-without-rinse",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
        ],
        lora=False,
        batch_size=256,
        num_workers=64,
        fsdp_devices=4,
        include_low=False,
        use_good_bad_action_prompt=False,
        gradient_accumulation_steps=1,
        exp_name="no_rinse_cam3_fullft_return_home_29repo_bs256_nw64_fsdp4_20260520",
        checkpoint_base_dir="/workspace/openpi0.5-rtc/checkpoints",
        wandb_enabled=True,
        overwrite=False,
        resume=True,
        # 2026-05-22 resume setup: keep the same checkpoint directory and
        # continue from the latest saved step. The three turn-over no-rinse
        # repos remain weighted to five total copies each, and free-spinning
        # merged-adjust-pickup has ten additional copies.
        num_train_steps=60_000,
        assets=_transforms.AssetsConfig(
            assets_dir="assets/eii_data_system_without_rinse_cam3_fullft_h200_return_home_29repo",
            asset_id="trossen",
        ),
    ),
    _make_twist_train_config(
        "eii_data_system_without_rinse_cam3_fullft_h200_have_cap_water_return_home_49repo",
        repo_ids=[
            "lyl472324464/2025-09-15-twist-one-bottle-no-box-in-the-front-without-rinse-merged-adjust-pickup",
            "lyl472324464/2025-12-10-twist-one-bottle-merged-adjust-pickup",
            "lyl472324464/2025-12-23-twist-one-bottle-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-01-20-twist-one-bottle-merged-adjust-pickup",
            "lyl472324464/2026-02-03-no-cap-and-direction-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-03-04-one-direction-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026.03.12_one_have_cap-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026.03.12_one_have_cap_direction-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-03-12-one-havent-cap-merged-adjust-pickup",
            "lyl472324464/2026-03-12-one-havent-cap-direction-merged-adjust-pickup",
            "lyl472324464/2026-04-21_direction-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-04-21_direction_2-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-04-21_direction_haven-t_cap-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-04-21_direction_havent_cap_water-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-04-23_direction_have_cap_water-lerobot-without-rinse",
            "lyl472324464/2026-04-23_direction_havent_cap_water-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-04-27direction_have_cap_water-lerobot-without-rinse",
            "lyl472324464/2026-04-27_direction_have_cap_water2-lerobot-without-rinse",
            "lyl472324464/2026-04-28_direction_have_cap_water-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-04-28_direction_have_cap_water2-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-01_turn_over-without-rinse",
            "lyl472324464/2026-05-03_turn_over-without-rinse",
            "lyl472324464/2026-05-04_turn_over-without-rinse",
            "lyl472324464/2026-05-01_turn_over-without-rinse",
            "lyl472324464/2026-05-03_turn_over-without-rinse",
            "lyl472324464/2026-05-04_turn_over-without-rinse",
            "lyl472324464/2026-05-01_turn_over-without-rinse",
            "lyl472324464/2026-05-03_turn_over-without-rinse",
            "lyl472324464/2026-05-04_turn_over-without-rinse",
            "lyl472324464/2026-05-01_turn_over-without-rinse",
            "lyl472324464/2026-05-03_turn_over-without-rinse",
            "lyl472324464/2026-05-04_turn_over-without-rinse",
            "lyl472324464/2026-05-01_turn_over-without-rinse",
            "lyl472324464/2026-05-03_turn_over-without-rinse",
            "lyl472324464/2026-05-04_turn_over-without-rinse",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_cap-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_twist-lerobot-truncated-return-home-exp-truncated-return-home-20260520-095140",
            "lyl472324464/2026-05-12_twist-lerobot-truncated-return-home-exp-truncated-return-home-20260520-095140",
            "lyl472324464/2026-05-12_twist2-lerobot-truncated-return-home-exp-truncated-return-home-20260520-095140",
        ],
        lora=False,
        batch_size=256,
        num_workers=64,
        fsdp_devices=4,
        include_low=False,
        use_good_bad_action_prompt=True,
        gradient_accumulation_steps=1,
        exp_name="no_rinse_cam3_fullft_have_cap_water_return_home_49repo_bs256_nw64_fsdp4_20260527",
        checkpoint_base_dir="/workspace/openpi0.5-rtc/checkpoints",
        wandb_enabled=True,
        overwrite=True,
        resume=False,
        num_train_steps=60_000,
        assets=_transforms.AssetsConfig(
            assets_dir="assets/eii_data_system_without_rinse_cam3_fullft_h200_have_cap_water_return_home_49repo",
            asset_id="aloha",
        ),
    ),
    _make_twist_train_config(
        "eii_data_system_without_rinse_cam3_fullft_h200_have_cap_water_return_home_drop_empty_x3_51repo",
        repo_ids=[
            "lyl472324464/2025-09-15-twist-one-bottle-no-box-in-the-front-without-rinse-merged-adjust-pickup",
            "lyl472324464/2025-12-10-twist-one-bottle-merged-adjust-pickup",
            "lyl472324464/2025-12-23-twist-one-bottle-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-01-20-twist-one-bottle-merged-adjust-pickup",
            "lyl472324464/2026-02-03-no-cap-and-direction-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-03-04-one-direction-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026.03.12_one_have_cap-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026.03.12_one_have_cap_direction-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-03-12-one-havent-cap-merged-adjust-pickup",
            "lyl472324464/2026-03-12-one-havent-cap-direction-merged-adjust-pickup",
            "lyl472324464/2026-04-21_direction-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-04-21_direction_2-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-04-21_direction_haven-t_cap-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-04-21_direction_havent_cap_water-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-04-23_direction_have_cap_water-lerobot-without-rinse",
            "lyl472324464/2026-04-23_direction_havent_cap_water-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-04-27direction_have_cap_water-lerobot-without-rinse",
            "lyl472324464/2026-04-27_direction_have_cap_water2-lerobot-without-rinse",
            "lyl472324464/2026-04-28_direction_have_cap_water-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-04-28_direction_have_cap_water2-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-01_turn_over-without-rinse",
            "lyl472324464/2026-05-03_turn_over-without-rinse",
            "lyl472324464/2026-05-04_turn_over-without-rinse",
            "lyl472324464/2026-05-01_turn_over-without-rinse",
            "lyl472324464/2026-05-03_turn_over-without-rinse",
            "lyl472324464/2026-05-04_turn_over-without-rinse",
            "lyl472324464/2026-05-01_turn_over-without-rinse",
            "lyl472324464/2026-05-03_turn_over-without-rinse",
            "lyl472324464/2026-05-04_turn_over-without-rinse",
            "lyl472324464/2026-05-01_turn_over-without-rinse",
            "lyl472324464/2026-05-03_turn_over-without-rinse",
            "lyl472324464/2026-05-04_turn_over-without-rinse",
            "lyl472324464/2026-05-01_turn_over-without-rinse",
            "lyl472324464/2026-05-03_turn_over-without-rinse",
            "lyl472324464/2026-05-04_turn_over-without-rinse",
            "lyl472324464/2026-05-11_cap-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_twist-lerobot-truncated-return-home-exp-truncated-return-home-20260520-095140",
            "lyl472324464/2026-05-12_twist-lerobot-truncated-return-home-exp-truncated-return-home-20260520-095140",
            "lyl472324464/2026-05-12_twist2-lerobot-truncated-return-home-exp-truncated-return-home-20260520-095140",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-05-11_free-spinning-lerobot-without-rinse-merged-adjust-pickup",
            "lyl472324464/2026-08-03-02-drop-empty-bottle-without-rinse",
            "lyl472324464/2026-08-03-02-drop-empty-bottle-without-rinse",
            "lyl472324464/2026-08-03-02-drop-empty-bottle-without-rinse",
            "lyl472324464/2026-08-03-03-drop-empty-bottle-without-rinse",
            "lyl472324464/2026-08-03-03-drop-empty-bottle-without-rinse",
            "lyl472324464/2026-08-03-03-drop-empty-bottle-without-rinse",
            "lyl472324464/2026-08-03-04-drop-empty-bottle-without-rinse",
            "lyl472324464/2026-08-03-04-drop-empty-bottle-without-rinse",
            "lyl472324464/2026-08-03-04-drop-empty-bottle-without-rinse",
        ],
        lora=False,
        batch_size=256,
        num_workers=64,
        fsdp_devices=4,
        include_low=False,
        use_good_bad_action_prompt=True,
        gradient_accumulation_steps=1,
        exp_name="no_rinse_cam3_fullft_have_cap_water_return_home_drop_empty_x3_51repo_bs256_nw64_fsdp4_20260803",
        checkpoint_base_dir="/workspace/openpi0.5-rtc/checkpoints",
        wandb_enabled=True,
        overwrite=True,
        resume=False,
        num_train_steps=60_000,
        assets=_transforms.AssetsConfig(
            assets_dir=(
                "assets/"
                "eii_data_system_without_rinse_cam3_fullft_h200_have_cap_water_return_home_drop_empty_x3_51repo"
            ),
            asset_id="aloha",
        ),
    ),
    _make_twist_train_config(
        "eii_data_system_without_rinse_cam3_fullft_h200_have_cap_water_return_home_drop_empty_x1_original_45repo",
        repo_ids=[
            # Current original LeRobot repos recorded by the production data
            # platform on 2026-08-19. Do not substitute merged-adjust-pickup
            # or truncated-return-home derivatives in this configuration.
            "lyl472324464/2025-09-15-twist-one-bottle-no-box-in-the-front-without-rinse",
            "lyl472324464/2025-12-10-twist-one-bottle-without-rinse",
            "lyl472324464/2025-12-23-twist-one-bottle-without-rinse",
            "lyl472324464/2026-01-20-twist-one-bottle-without-rinse",
            "lyl472324464/2026-02-03-no-cap-and-direction-without-rinse",
            "lyl472324464/2026-03-04-one-direction-without-rinse",
            "lyl472324464/2026.03.12_one_have_cap-without-rinse",
            "lyl472324464/2026.03.12_one_have_cap_direction-without-rinse",
            "lyl472324464/2026-03-12-one-havent-cap-without-rinse",
            "lyl472324464/2026-03-12-one-havent-cap-direction-without-rinse",
            "lyl472324464/2026-04-21_direction-without-rinse",
            "lyl472324464/2026-04-21_direction_2-without-rinse",
            "lyl472324464/2026-04-21_direction_haven-t_cap-without-rinse",
            "lyl472324464/2026-04-21_direction_havent_cap_water-without-rinse",
            "lyl472324464/2026-04-23_direction_have_cap_water-without-rinse",
            "lyl472324464/2026-04-23_direction_havent_cap_water-without-rinse",
            "lyl472324464/2026-04-27direction_have_cap_water-without-rinse",
            "lyl472324464/2026-04-27_direction_have_cap_water2-without-rinse",
            "lyl472324464/2026-04-28_direction_have_cap_water-without-rinse",
            "lyl472324464/2026-04-28_direction_have_cap_water2-without-rinse",
            # Preserve the existing 5x sampling weight for each turn-over repo.
            "lyl472324464/2026-05-01_turn_over-without-rinse",
            "lyl472324464/2026-05-03_turn_over-without-rinse",
            "lyl472324464/2026-05-04_turn_over-without-rinse",
            "lyl472324464/2026-05-01_turn_over-without-rinse",
            "lyl472324464/2026-05-03_turn_over-without-rinse",
            "lyl472324464/2026-05-04_turn_over-without-rinse",
            "lyl472324464/2026-05-01_turn_over-without-rinse",
            "lyl472324464/2026-05-03_turn_over-without-rinse",
            "lyl472324464/2026-05-04_turn_over-without-rinse",
            "lyl472324464/2026-05-01_turn_over-without-rinse",
            "lyl472324464/2026-05-03_turn_over-without-rinse",
            "lyl472324464/2026-05-04_turn_over-without-rinse",
            "lyl472324464/2026-05-01_turn_over-without-rinse",
            "lyl472324464/2026-05-03_turn_over-without-rinse",
            "lyl472324464/2026-05-04_turn_over-without-rinse",
            "lyl472324464/2026-05-11_cap-without-rinse",
            "lyl472324464/2026-05-11_twist-without-rinse",
            "lyl472324464/2026-05-12_twist-without-rinse",
            "lyl472324464/2026-05-12_twist2-without-rinse",
            # Preserve the existing 3x free-spinning weight.
            "lyl472324464/2026-05-11_free-spinning-without-rinse",
            "lyl472324464/2026-05-11_free-spinning-without-rinse",
            "lyl472324464/2026-05-11_free-spinning-without-rinse",
            # Dedicated target-subtask datasets, each sampled at 1x.
            # Temporarily disabled pending further use.
            # "lyl472324464/2026-08-03-01-drop-empty-bottle-without-rinse",
            # "lyl472324464/2026-08-03-02-drop-empty-bottle-without-rinse",
            # "lyl472324464/2026-08-03-03-drop-empty-bottle-without-rinse",
            # "lyl472324464/2026-08-03-04-drop-empty-bottle-without-rinse",
            "lyl472324464/2026-08-20-drop-empty-bottle-without-rinse",
            "lyl472324464/2026-08-24-drop-empty-bottle-without-rinse",
            "lyl472324464/2026-08-25-drop-empty-bottle-without-rinse",
        ],
        lora=False,
        # Global microbatch 128 x 2 gradient accumulation = effective batch 256.
        batch_size=128,
        num_workers=128,
        fsdp_devices=8,
        include_low=False,
        use_good_bad_action_prompt=True,
        gradient_accumulation_steps=2,
        image_resolution=(448, 448),
        exp_name="no_rinse_cam3_fullft_have_cap_water_return_home_drop_empty_x1_original_45repo_448_bs128_ga2_nw128_fsdp8_20260826",
        checkpoint_base_dir="/workspace/openpi0.5-rtc/checkpoints",
        wandb_enabled=True,
        overwrite=True,
        resume=False,
        num_train_steps=60_000,
        assets=_transforms.AssetsConfig(
            assets_dir=(
                "assets/"
                "eii_data_system_without_rinse_cam3_fullft_h200_have_cap_water_return_home_drop_empty_x1_original_45repo"
            ),
            asset_id="aloha",
        ),
    ),
    _make_twist_train_config(
        "eii_data_system_with_rinse_cam3_fullft_h200_original_59repo",
        repo_ids=[
            # Production /console/aloha/rinse snapshot, 2026-09-14.
            # 46 distinct completed original with-rinse repos; 60 weighted entries.
            # Preserve baseline weights: turn-over 5x, free-spinning 3x, others 1x.
            # Generated 2026-09-10T11:36:03.035881+09:00; weight 1x.
            "lyl472324464/2025-09-15-twist-one-bottle-no-box-in-the-front-with-rinse",
            # Generated 2026-09-10T13:28:00.661890+09:00; weight 1x.
            "lyl472324464/2025-12-10-twist-one-bottle-with-rinse",
            # Generated 2026-09-10T14:15:25.690841+09:00; weight 1x.
            "lyl472324464/2025-12-23-twist-one-bottle-with-rinse",
            # Generated 2026-09-10T14:31:29.504728+09:00; weight 1x.
            "lyl472324464/2026-01-20-twist-one-bottle-with-rinse",
            # Generated 2026-09-10T15:11:12.445889+09:00; weight 1x.
            "lyl472324464/2026-01-28-twist-many-bottle-with-rinse",
            # Generated 2026-09-10T15:42:15.543037+09:00; weight 1x.
            "lyl472324464/2026-02-03-no-cap-and-direction-with-rinse",
            # Generated 2026-09-10T16:04:33.950746+09:00; weight 1x.
            "lyl472324464/2026-03-04-one-direction-with-rinse",
            # Generated 2026-09-10T16:36:59.305617+09:00; weight 1x.
            "lyl472324464/2026-03-05-two-direction-with-rinse",
            # Generated 2026-09-11T05:06:04.330684+09:00; weight 1x.
            "lyl472324464/2026-03-12-one-havent-cap-direction-with-rinse",
            # Generated 2026-09-11T05:02:35.366577+09:00; weight 1x.
            "lyl472324464/2026-03-12-one-havent-cap-with-rinse",
            # Generated 2026-09-10T17:37:44.282025+09:00; weight 1x.
            "lyl472324464/2026-04-21_direction_2-with-rinse",
            # Generated 2026-09-10T17:56:03.625319+09:00; weight 1x.
            "lyl472324464/2026-04-21_direction_haven-t_cap-with-rinse",
            # Generated 2026-09-10T18:19:36.632626+09:00; weight 1x.
            "lyl472324464/2026-04-21_direction_havent_cap_water-with-rinse",
            # Generated 2026-09-10T17:16:33.942779+09:00; weight 1x.
            "lyl472324464/2026-04-21_direction-with-rinse",
            # Generated 2026-09-10T18:32:01.738772+09:00; weight 1x.
            "lyl472324464/2026-04-23_direction_have_cap_water-with-rinse",
            # Generated 2026-09-10T19:27:36.904547+09:00; weight 1x.
            "lyl472324464/2026-04-23_direction_havent_cap_water-with-rinse",
            # Generated 2026-09-10T19:58:20.475633+09:00; weight 1x.
            "lyl472324464/2026-04-27_direction_have_cap_water2-with-rinse",
            # Generated 2026-09-10T20:46:12.048432+09:00; weight 1x.
            "lyl472324464/2026-04-27direction_have_cap_water-with-rinse",
            # Generated 2026-09-10T21:23:18.733193+09:00; weight 1x.
            "lyl472324464/2026-04-28_direction_have_cap_water-with-rinse",
            # Generated 2026-09-10T21:53:59.078519+09:00; weight 1x.
            "lyl472324464/2026-04-28_direction_have_cap_water2-with-rinse",
            # Generated 2026-09-10T21:58:36.900600+09:00; weight 5x.
            "lyl472324464/2026-05-01_turn_over-with-rinse",
            "lyl472324464/2026-05-01_turn_over-with-rinse",
            "lyl472324464/2026-05-01_turn_over-with-rinse",
            "lyl472324464/2026-05-01_turn_over-with-rinse",
            "lyl472324464/2026-05-01_turn_over-with-rinse",
            # Generated 2026-09-10T22:15:11.947129+09:00; weight 1x.
            "lyl472324464/2026-05-01_water1-with-rinse",
            # Generated 2026-09-10T22:41:36.120763+09:00; weight 5x.
            "lyl472324464/2026-05-03_turn_over-with-rinse",
            "lyl472324464/2026-05-03_turn_over-with-rinse",
            "lyl472324464/2026-05-03_turn_over-with-rinse",
            "lyl472324464/2026-05-03_turn_over-with-rinse",
            "lyl472324464/2026-05-03_turn_over-with-rinse",
            # Generated 2026-09-10T23:52:27.314844+09:00; weight 1x.
            "lyl472324464/2026-05-04_direction-twist-water-with-rinse",
            # Generated 2026-09-10T23:05:55.374378+09:00; weight 1x.
            "lyl472324464/2026-05-04_direction-with-rinse",
            # Generated 2026-09-11T00:12:19.091116+09:00; weight 5x.
            "lyl472324464/2026-05-04_turn_over-with-rinse",
            "lyl472324464/2026-05-04_turn_over-with-rinse",
            "lyl472324464/2026-05-04_turn_over-with-rinse",
            "lyl472324464/2026-05-04_turn_over-with-rinse",
            "lyl472324464/2026-05-04_turn_over-with-rinse",
            # Generated 2026-09-11T01:57:44.997938+09:00; weight 1x.
            "lyl472324464/2026-05-05_direction-water-with-rinse",
            # Generated 2026-09-11T02:02:40.449965+09:00; weight 1x.
            "lyl472324464/2026-05-05_water-with-rinse",
            # Generated 2026-09-11T02:38:42.542022+09:00; weight 1x.
            "lyl472324464/2026-05-07_water-with-rinse",
            # Generated 2026-09-11T02:49:08.989975+09:00; weight 1x.
            "lyl472324464/2026-05-11_cap-with-rinse",
            # Generated 2026-09-11T03:00:11.582164+09:00; weight 3x.
            "lyl472324464/2026-05-11_free-spinning-with-rinse",
            "lyl472324464/2026-05-11_free-spinning-with-rinse",
            "lyl472324464/2026-05-11_free-spinning-with-rinse",
            # Generated 2026-09-11T03:23:13.530880+09:00; weight 1x.
            "lyl472324464/2026-05-11_twist-with-rinse",
            # Generated 2026-09-11T03:43:20.260625+09:00; weight 1x.
            "lyl472324464/2026-05-12_insert-to-nozzle_realign-with-rinse",
            # Generated 2026-09-11T04:15:08.205294+09:00; weight 1x.
            "lyl472324464/2026-05-12_twist-with-rinse",
            # Generated 2026-09-11T04:32:53.675625+09:00; weight 1x.
            "lyl472324464/2026-05-12_twist2-with-rinse",
            # Generated 2026-09-11T04:39:57.664222+09:00; weight 1x.
            "lyl472324464/2026-05-13-insert-to-nozzle-no-cap-with-rinse",
            # Generated 2026-09-11T11:17:28.024695+09:00; weight 1x.
            "lyl472324464/2026-09-10-01-twist-and-wash-with-rinse",
            # Generated 2026-09-11T12:32:03.843249+09:00; weight 1x.
            "lyl472324464/2026-09-10-02-twist-and-wash-with-rinse",
            # Generated 2026-09-11T14:16:47.410987+09:00; weight 1x.
            "lyl472324464/2026-09-10-03-twist-and-wash-with-rinse",
            # Generated 2026-09-11T04:59:51.282723+09:00; weight 1x.
            "lyl472324464/2026.03.12_one_have_cap_direction-with-rinse",
            # Generated 2026-09-11T04:49:29.262054+09:00; weight 1x.
            "lyl472324464/2026.03.12_one_have_cap-with-rinse",
            # Generated 2026-09-11T05:19:07.327368+09:00; weight 1x.
            "lyl472324464/2026.03.12_two_have_all_left-with-rinse",
            # Generated 2026-09-11T05:35:21.155386+09:00; weight 1x.
            "lyl472324464/2026.03.12_two_have_cap_all_right-with-rinse",
            # Generated 2026-09-11T05:53:00.511766+09:00; weight 1x.
            "lyl472324464/2026.03.12_two_have_cap_one_right-with-rinse",
            # Generated 2026-09-11T06:20:59.581731+09:00; weight 1x.
            "lyl472324464/2026.03.16_twist_many-with-rinse",
            # November 2025 datasets remain excluded, matching the baseline policy.
            # "lyl472324464/2025-11-06-twist-many-bottles-with-rinse",
            # "lyl472324464/2025-11-14-twist-two-bottles-with-rinse",
            # "lyl472324464/2025-11-18-twist-two-bottles-with-rinse",
            # "lyl472324464/2025-11-26-twist-two-bottles-with-rinse",
            # Completed; included at weight 1x on 2026-09-14.
            "lyl472324464/2026-09-11-end-with-rinse",
        ],
        lora=False,
        batch_size=128,
        num_workers=96,
        fsdp_devices=4,
        include_low=False,
        use_good_bad_action_prompt=True,
        gradient_accumulation_steps=2,
        image_resolution=(448, 448),
        exp_name="rinse_cam3_fullft_original_60entries_448_bs128_ga2_scan_nw96_fsdp4_20260914",
        checkpoint_base_dir="/workspace/openpi0.5-rtc/checkpoints",
        wandb_enabled=True,
        overwrite=False,
        resume=False,
        num_train_steps=60_000,
        # Compute rinse-specific norm stats before training; do not reuse no-rinse stats.
        assets=_transforms.AssetsConfig(
            assets_dir="assets/eii_data_system_with_rinse_cam3_fullft_h200_original_59repo",
            asset_id="aloha",
        ),
    ),
    _make_twist_train_config(
        "debug_training_time_rtc_lora",
        repo_ids=["lyl472324464/2026-04-23_direction_have_cap_water-lerobot-without-rinse"],
        lora=True,
        batch_size=1,
        num_workers=0,
        fsdp_devices=1,
        include_low=False,
        use_good_bad_action_prompt=True,
        gradient_accumulation_steps=1,
        training_time_rtc=True,
        rtc_max_delay=10,
        video_memory_num_frames=5,
        video_memory_stride_seconds=1.0,
        exp_name="debug_training_time_rtc_lora_bs1",
        checkpoint_base_dir="/home/eii/openpi0.5-rtc/checkpoints",
        wandb_enabled=False,
        overwrite=True,
        resume=False,
        num_train_steps=10,
        assets=_transforms.AssetsConfig(
            assets_dir="assets/eii_data_system_without_rinse_cam3_fullft_h200_have_cap_water_return_home_49repo",
            asset_id="aloha",
        ),
    ),
    _make_twist_train_config(
        "debug_image_resolution_448_lora",
        repo_ids=["lyl472324464/2026-04-23_direction_have_cap_water-lerobot-without-rinse"],
        lora=True,
        batch_size=1,
        num_workers=0,
        fsdp_devices=1,
        include_low=False,
        use_good_bad_action_prompt=True,
        gradient_accumulation_steps=1,
        image_resolution=(448, 448),
        exp_name="debug_image_resolution_448_lora_bs1",
        checkpoint_base_dir="/home/eii/openpi0.5-rtc/checkpoints",
        wandb_enabled=False,
        overwrite=True,
        resume=False,
        num_train_steps=10,
        assets=_transforms.AssetsConfig(
            assets_dir="assets/eii_data_system_without_rinse_cam3_fullft_h200_have_cap_water_return_home_49repo",
            asset_id="aloha",
        ),
    ),
    _make_twist_train_config(
        "eii_rinse_11repo_cam4_fullft",
        repo_ids=[
            "lyl472324464/2026-05-01_turn_over-lerobot-with-rinse",
            "lyl472324464/2026-05-01_water1-lerobot-with-rinse",
            "lyl472324464/2026-05-03_turn_over-lerobot-with-rinse",
            "lyl472324464/2026-05-04_direction-twist-water-lerobot-with-rinse",
            "lyl472324464/2026-05-04_turn_over-lerobot-with-rinse",
            "lyl472324464/2026-05-04_direction-lerobot-with-rinse",
            "lyl472324464/2026-05-05_direction-water-lerobot-with-rinse",
            "lyl472324464/2026-05-05_water-lerobot-with-rinse",
            "lyl472324464/2026-05-07_water-lerobot-with-rinse",
            "lyl472324464/2026-05-12_insert-to-nozzle_realign-lerobot-with-rinse",
            "lyl472324464/2026-05-13-insert-to-nozzle-no-cap-with-rinse",
            "lyl472324464/2026-05-12_insert-to-nozzle_realign-lerobot-with-rinse",
            "lyl472324464/2026-05-12_insert-to-nozzle_realign-lerobot-with-rinse",
            "lyl472324464/2026-05-12_insert-to-nozzle_realign-lerobot-with-rinse",
            "lyl472324464/2026-05-12_insert-to-nozzle_realign-lerobot-with-rinse",
            "lyl472324464/2026-05-13-insert-to-nozzle-no-cap-with-rinse",
            "lyl472324464/2026-05-13-insert-to-nozzle-no-cap-with-rinse",
            "lyl472324464/2026-05-13-insert-to-nozzle-no-cap-with-rinse",
            "lyl472324464/2026-05-13-insert-to-nozzle-no-cap-with-rinse",
        ],
        lora=False,
        batch_size=256,
        num_workers=128,
        include_low=True,
        use_good_bad_action_prompt=True,
        gradient_accumulation_steps=1,
        assets=_transforms.AssetsConfig(
            assets_dir="assets/eii_rinse_11repo_cam4_fullft",
            asset_id="trossen",
        ),
    ),
    TrainConfig(
        name="debug",
        data=LeRobotAlohaDataConfig(
            repo_ids=["lyl472324464/2026-03-09-inference-with-and-without-cap"],
            transform_pipeline=_transforms.AlohaTransformPipeline(
                include_low=False,
                use_good_bad_action_prompt=False,
                image_resolution=(224, 224),
                max_token_len=200,
                discrete_state_input=True,
                assets=_transforms.AssetsConfig(
                    assets_dir="assets/debug",
                    asset_id="trossen",
                ),
                use_quantile_norm=True,
                video_memory_num_frames=1,
                video_memory_stride_seconds=1.0,
                adapt_to_pi=True,
                use_delta_joint_actions=True,
                action_dim=32,
            ),
        ),
        batch_size=2,
        model=pi0_config.Pi0Config(
            paligemma_variant="dummy",
            action_expert_variant="dummy",
        ),
        save_interval=100,
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        wandb_enabled=False,
    ),
]

# Four-camera rinse restart. Dates refer to collection dates in repo names,
# not the September regeneration timestamps. Preserve the original sampling weights.
_rinse_april_source = next(
    cfg for cfg in _CONFIGS if cfg.name == "eii_data_system_with_rinse_cam3_fullft_h200_original_59repo"
)
_rinse_april_repos = [
    repo for repo in _rinse_april_source.data.repo_ids
    if repo.split("/", 1)[1][:10].replace(".", "-") >= "2026-04-01"
]
assert len(set(_rinse_april_repos)) == 30 and len(_rinse_april_repos) == 44
_CONFIGS.append(
    _make_twist_train_config(
        "eii_data_system_with_rinse_cam4_fullft_h200_from_april_original_30repo",
        repo_ids=_rinse_april_repos,
        lora=False,
        batch_size=64,
        num_workers=96,
        fsdp_devices=4,
        include_low=True,
        use_good_bad_action_prompt=True,
        gradient_accumulation_steps=4,
        image_resolution=(448, 448),
        max_token_len=200,
        exp_name="rinse_cam4_april_30repo_44entries_448_bs64_ga4_scan_nw96_fsdp4_fd65536_20260915",
        checkpoint_base_dir="/workspace/openpi0.5-rtc/checkpoints",
        wandb_enabled=True,
        overwrite=False,
        resume=False,
        num_train_steps=60_000,
        assets=_transforms.AssetsConfig(
            assets_dir="assets/eii_data_system_with_rinse_cam4_fullft_h200_from_april_original_30repo",
            asset_id="aloha",
        ),
    )
)

# 独立数据清单：38个不同仓库，按权重展开后共52个条目。
# 按1x → 3x → 5x分组；每组按仓库名中的采集日期从早到晚排列。
# 权重通过重复条目表达：1x写1次、3x连续写3次、5x连续写5次，请勿去重。
# 这里的倍数是仓库采样的相对权重，不表示各仓库最终样本占比相同。
_RINSE_CAM4_APRIL_ORIGINAL_38REPO_REPOS = [
    # ---------- 1x：34个仓库，每个出现1次，共34个条目 ----------
    "lyl472324464/2026-04-21_direction_2-with-rinse",
    "lyl472324464/2026-04-21_direction_haven-t_cap-with-rinse",
    "lyl472324464/2026-04-21_direction_havent_cap_water-with-rinse",
    "lyl472324464/2026-04-21_direction-with-rinse",
    "lyl472324464/2026-04-23_direction_have_cap_water-with-rinse",
    "lyl472324464/2026-04-23_direction_havent_cap_water-with-rinse",
    "lyl472324464/2026-04-27_direction_have_cap_water2-with-rinse",
    "lyl472324464/2026-04-27direction_have_cap_water-with-rinse",
    "lyl472324464/2026-04-28_direction_have_cap_water-with-rinse",
    "lyl472324464/2026-04-28_direction_have_cap_water2-with-rinse",
    "lyl472324464/2026-05-01_water1-with-rinse",
    "lyl472324464/2026-05-04_direction-twist-water-with-rinse",
    "lyl472324464/2026-05-04_direction-with-rinse",
    "lyl472324464/2026-05-05_direction-water-with-rinse",
    "lyl472324464/2026-05-05_water-with-rinse",
    "lyl472324464/2026-05-07_water-with-rinse",
    "lyl472324464/2026-05-11_cap-with-rinse",
    "lyl472324464/2026-05-11_twist-with-rinse",
    "lyl472324464/2026-05-12_insert-to-nozzle_realign-with-rinse",
    "lyl472324464/2026-05-12_twist-with-rinse",
    "lyl472324464/2026-05-12_twist2-with-rinse",
    "lyl472324464/2026-05-13-insert-to-nozzle-no-cap-with-rinse",
    "lyl472324464/2026-09-10-01-twist-and-wash-with-rinse",
    "lyl472324464/2026-09-10-02-twist-and-wash-with-rinse",
    "lyl472324464/2026-09-10-03-twist-and-wash-with-rinse",
    "lyl472324464/2026-09-11-end-with-rinse",
    # 以下8个新增仓库也均为1x；与上方仓库一起按采集日期排列。
    "lyl472324464/2026-09-28_insert_01-lerobot-with-rinse",
    "lyl472324464/2026-09-28_insert_02-lerobot-with-rinse",
    "lyl472324464/2026-10-05_insert_01-lerobot-with-rinse",
    "lyl472324464/2026-10-05_insert_02-lerobot-with-rinse",
    "lyl472324464/2026-10-05_insert_03-lerobot-with-rinse",
    "lyl472324464/2026-10-05_insert_04-rinse-with-rinse",
    "lyl472324464/2026-10-07_insert_01-lerobot-with-rinse",
    "lyl472324464/2026-10-07_insert_02-lerobot-with-rinse",

    # ---------- 3x：1个仓库，连续出现3次，共3个条目 ----------
    # 2026-05-11：空转数据（free-spinning）。
    "lyl472324464/2026-05-11_free-spinning-with-rinse",
    "lyl472324464/2026-05-11_free-spinning-with-rinse",
    "lyl472324464/2026-05-11_free-spinning-with-rinse",

    # ---------- 5x：3个仓库，每个连续出现5次，共15个条目 ----------
    # 翻转数据（turn-over），按05-01、05-03、05-04的采集日期排列。
    # 2026-05-01：5次。
    "lyl472324464/2026-05-01_turn_over-with-rinse",
    "lyl472324464/2026-05-01_turn_over-with-rinse",
    "lyl472324464/2026-05-01_turn_over-with-rinse",
    "lyl472324464/2026-05-01_turn_over-with-rinse",
    "lyl472324464/2026-05-01_turn_over-with-rinse",
    # 2026-05-03：5次。
    "lyl472324464/2026-05-03_turn_over-with-rinse",
    "lyl472324464/2026-05-03_turn_over-with-rinse",
    "lyl472324464/2026-05-03_turn_over-with-rinse",
    "lyl472324464/2026-05-03_turn_over-with-rinse",
    "lyl472324464/2026-05-03_turn_over-with-rinse",
    # 2026-05-04：5次。
    "lyl472324464/2026-05-04_turn_over-with-rinse",
    "lyl472324464/2026-05-04_turn_over-with-rinse",
    "lyl472324464/2026-05-04_turn_over-with-rinse",
    "lyl472324464/2026-05-04_turn_over-with-rinse",
    "lyl472324464/2026-05-04_turn_over-with-rinse",
]
assert len(set(_RINSE_CAM4_APRIL_ORIGINAL_38REPO_REPOS)) == 38
assert len(_RINSE_CAM4_APRIL_ORIGINAL_38REPO_REPOS) == 52

# Explicit training config; no cloning or patching of another config object.
_CONFIGS.append(
    _make_twist_train_config(
        "eii_with_rinse_cam4_fullft_from_april_original_38repo",
        repo_ids=_RINSE_CAM4_APRIL_ORIGINAL_38REPO_REPOS,
        lora=False,
        batch_size=256,
        num_workers=96,
        fsdp_devices=8,
        include_low=True,
        use_good_bad_action_prompt=True,
        gradient_accumulation_steps=1,
        image_resolution=(224, 224),
        max_token_len=200,
        exp_name="rinse_cam4_april_38repo_52entries_224_bs256_ga1_scan_nw96_fsdp8_fd65536",
        checkpoint_base_dir="/workspace/openpi0.5-rtc/checkpoints",
        wandb_enabled=True,
        overwrite=False,
        resume=False,
        num_train_steps=22_000,
        save_interval=2_000,
        keep_period=2_000,
        # Intentionally reuse the 30-repo normalization assets unchanged.
        assets=_transforms.AssetsConfig(
            assets_dir="assets/eii_data_system_with_rinse_cam4_fullft_h200_from_april_original_30repo",
            asset_id="aloha",
        ),
    )
)

_CONFIGS[0] = dataclasses.replace(_CONFIGS[0], policy_metadata=_TROSSEN_RESET_POSE)

if len({config.name for config in _CONFIGS}) != len(_CONFIGS):
    raise ValueError("Config names must be unique.")

_CONFIGS_DICT = {config.name: config for config in _CONFIGS}


def cli() -> TrainConfig:
    return tyro.extras.overridable_config_cli({k: (k, v) for k, v in _CONFIGS_DICT.items()})


def get_config(config_name: str) -> TrainConfig:
    """Get a config by name."""
    if config_name not in _CONFIGS_DICT:
        closest = difflib.get_close_matches(config_name, _CONFIGS_DICT.keys(), n=1, cutoff=0.0)
        closest_str = f" Did you mean '{closest[0]}'? " if closest else ""
        raise ValueError(f"Config '{config_name}' not found.{closest_str}")
    return _CONFIGS_DICT[config_name]
