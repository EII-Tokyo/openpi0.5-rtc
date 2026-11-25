"""Opt-in checkpoint-bound eight/nine-task Sol wrapper for the standard policy server; no deployment side effects."""
import os
from openpi.shared.long_memory import LongMemoryConfig
from openpi_client.runtime.long_memory_high_level import GptMemoryBackend, LongMemoryPolicy, MemorySupervisor, CAMERAS


def install(policy, metadata):
    runtime = metadata['runtime']
    settings = runtime.get('long_memory')
    if settings is None:
        raise ValueError('Sol inference requires a completed-memory checkpoint')
    # Never infer task numbering from the current source branch alone.
    from openpi.serving.task_contract import task_contract
    contract = task_contract(runtime.get('task_catalog_version', ''))
    if runtime['video_input']['num_frames'] != 1 or runtime['video_input']['mosaic'] is not None:
        raise ValueError('Sol current-four-view inference requires single-frame camera observations')
    publisher = None
    if os.environ.get('OPENPI_HIGH_LEVEL_STATUS_REDIS', 'false').lower() == 'true':
        from openpi.serving.high_level_status import RedisHighLevelStatus
        publisher = RedisHighLevelStatus.from_environment(
            model='gpt-6.2-sol', checkpoint_step=runtime['video_input'].get('checkpoint_step'),
            interval_seconds=settings['update_seconds'], contract=contract)
    backend = GptMemoryBackend(archive_root=os.environ.get('OPENPI_HIGH_LEVEL_DATASET_DIR'),
                               status_publisher=publisher, contract=contract)
    supervisor = MemorySupervisor(backend, settings=LongMemoryConfig(**settings))
    runtime['high_level'] = {'enabled': True, 'reset_protocol': True, 'model': backend.model,
                             'wire_protocol': f'bottle_description_memory_current_task_index_1_to_{len(contract.tasks)}',
                             'prompt_version': contract.version,
                             'camera_keys': list(CAMERAS), 'image_history_seconds': 0,
                             'low_level_format': 'Bottle description / Memory / Current task',
                             'archive_required': True}
    return LongMemoryPolicy(policy, supervisor)
