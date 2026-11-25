"""Checkpoint-specific numbering must survive dispatch, application and web display."""
import json
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from openpi.serving.task_contract import task_contract
from openpi.serving.high_level_status import RedisHighLevelStatus
from openpi_client.runtime.long_memory_high_level import MemorySupervisor, parse_update

@pytest.mark.parametrize('prefix,count',[('eight_tasks_merged_adjust_pickup_v5',8),('nine_tasks_left_opening_cap_cleanup_v4',9)])
def test_catalog_flows_through_supervisor_and_display(prefix,count):
    c=task_contract(prefix)
    assert c.schema['properties']['current_task_index']['enum']==list(range(1,count+1))
    for i,task in enumerate(c.tasks,1):
        assert f'{i}. {task}' in c.prompt
        payload=dict(bottle_description='bottle',memory='',current_task_index=i)
        update=parse_update(payload,decoder=c.decode)
        assert update.state.current_task==task
        backend=SimpleNamespace(task_list=c.tasks,decoder=c.decode)
        s=MemorySupervisor(backend)
        try:
            f=Future();f.set_result((s.generation,10.,update,.5));s.future=f;s._poll()
            assert s.memory.current_task==task and s.error is None
        finally:s.close()
        client=Mock();client.get.return_value=None
        display=RedisHighLevelStatus(client,model='sol',checkpoint_step='11000',contract=c)
        display.event('finished',dict(seq=i,status='completed',prediction=payload),'one')
        assert display.state['current_task']==task
        assert display.state['prompt_contract']['response_schema']==c.schema

def test_indices_and_completion_boundaries_do_not_cross_catalogs():
    eight=task_contract('eight_tasks_merged_adjust_pickup_v5')
    nine=task_contract('nine_tasks_left_opening_cap_cleanup_v4')
    assert eight.tasks[1]=='Unscrew the bottle cap.'
    assert nine.tasks[1]=='Pick up the bottle with the left hand.'
    with pytest.raises(ValueError):eight.decode(dict(bottle_description='',memory='',current_task_index=9))
    with pytest.raises(ValueError):task_contract('unknown')
    with pytest.raises(ValueError):nine.decode(dict(bottle_description='',memory='I placed and released the bottle in the left trash bin.',current_task_index=4))


def test_nine_task_dispatch_archives_the_selected_prompt_and_schema(tmp_path,monkeypatch):
    """Exercise the real request builder with a local fake response, never a paid call."""
    import numpy as np
    from openpi.shared.long_memory import MemoryState
    from openpi_client.runtime.long_memory_high_level import GptMemoryBackend,CAMERAS
    contract=task_contract('nine_tasks_left_opening_cap_cleanup_v4')
    sent=[]
    def fake(request,**kwargs):
        body=json.loads(request.data);sent.append(body)
        response=Mock();response.__enter__=Mock(return_value=response);response.__exit__=Mock(return_value=False)
        payload=dict(bottle_description='bottle',memory='',current_task_index=9)
        response.read.return_value=json.dumps({'status':'completed','output':[{'content':[{'type':'output_text','text':json.dumps(payload)}]}]}).encode()
        return response
    monkeypatch.setattr('urllib.request.urlopen',fake)
    backend=GptMemoryBackend(api_key='test-only',archive_root=tmp_path,contract=contract)
    update=backend(task='Twist off the bottle cap',memory=MemoryState(),
                   frames=[(1.,{c:np.zeros((8,8,3),np.uint8) for c in CAMERAS})],
                   camera_timestamps={c:1. for c in CAMERAS},camera_timestamp_domain='unix_seconds')
    assert update.state.current_task==contract.tasks[8]
    assert sent[0]['input'][0]['content']==contract.prompt
    assert sent[0]['text']['format']['schema']==contract.schema
    assert update.archive_directory
