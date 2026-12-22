from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pilot_settings as s
import pilot_sol_preferences as policy


class Settings(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.bridge = base / 'pilot'
        for mock in (patch.multiple(s, STORE=base/'prefs.json', BRIDGE=self.bridge, VALUE=base/'value.json',
                                    CAPS=dict(session='a', runtime='one', twist=True, value_model=True, gpu_ready=True),
                                    FAILED=None), patch.object(policy,'ROOT',self.bridge)):
            mock.start()
            self.addCleanup(mock.stop)
        self.mon = SimpleNamespace(interval_ms=200, wake=threading.Event(),enabled=threading.Event(), state='off')

    def test_restart_checkpoint_and_unsupported_branch(self):
        for p in [dict(session='a',fast=False),dict(session='a',seconds=2.7),dict(layout='focus'),
                  dict(value_ms=300),dict(value_enabled=True)]:
            s.update(self.mon,p)
        saved = s.STORE.read_bytes()
        self.assertEqual(policy.preferences(), (2.7,'default'))
        s.CAPS = dict(runtime='tube')
        s.apply_value(self.mon,s.config())
        self.assertFalse(self.mon.enabled.is_set())
        self.assertFalse(s.snapshot(self.mon)['sol_writable'])
        self.assertFalse(s.snapshot(self.mon)['value_writable'])
        with self.assertRaises(RuntimeError):s.update(self.mon,dict(value_enabled=False))
        s.CAPS = dict(runtime='two',session='b',twist=True,value_model=True,gpu_ready=True)
        restart = SimpleNamespace(interval_ms=200, enabled=threading.Event(),wake=threading.Event(), state='off')
        s.apply_value(restart,s.config())
        self.assertTrue(restart.enabled.is_set())
        self.assertEqual(restart.interval_ms,300)
        self.assertEqual(s.snapshot(restart)['layout'],'focus')
        with self.assertRaises(RuntimeError):s.update(restart,dict(session='a',seconds=1))
        self.assertEqual(s.STORE.read_bytes(),saved)

    def test_capability_registration_and_stale_marker(self):
        s.mirror(s.config())
        model='/app/checkpoints/twist/run/20000'
        with patch.object(sys,'argv',['server','--model-dir',model]):
            policy.register('abc')
        container = dict(Id='c',Config=dict(Labels={'com.docker.compose.service':'openpi_server'},Cmd=['--model-dir',model]),
                         State=dict(StartedAt='2020-01-01T00:00:00.000000000Z'),
                         Mounts=[dict(Destination='/high-level-data',Source=str(self.bridge.parent))])
        with patch.object(s.discovery,'active_checkpoint',return_value=dict(path=model)),patch.object(s.discovery,'controller_command',return_value=['runtime']):
            self.assertEqual(s.discover([container])['session'],'abc')
            container['State']['StartedAt']='2999-01-01T00:00:00.000000000Z'
            self.assertNotIn('session',s.discover([container]))

    def test_exposure(self):
        cams={name:dict(auto_exposure=True, exposure_ms=15, min_ms=1, max_ms=160,
                        writable=True,auto_exposure_writable=True) for name in s.CAMERAS}
        writes=[]
        def api(change=None):
            if change:
                writes.append(change)
                for key in cams:
                    if change['camera'] in ('all',key):
                        cams[key]['auto_exposure']=change.get('auto_exposure',False)
                        if 'exposure_ms' in change:cams[key]['exposure_ms']=change['exposure_ms']
            return cams
        with patch.object(s,'camera_api',api):
            s.restore_exposure()
            self.assertEqual(len(s.config()['exposure']),4)
            cams['cam_low']['exposure_ms']=14
            s.restore_exposure()
            self.assertEqual(writes,[])
            change=dict(camera='cam_high',exposure_ms=25)
            s.update(self.mon,dict(exposure=change))
            cams['cam_high']['auto_exposure']=True
            s.CAPS['gopro']=True
            s.restore_exposure()
            with self.assertRaises(RuntimeError):s.update(self.mon,dict(exposure=change))
            self.assertEqual(writes,[change])
            s.CAPS['gopro']=False
            s.restore_exposure()
            s.restore_exposure()
            self.assertEqual(writes,[change,change])

    def test_invalid_and_read_only(self):
        for p in [dict(fast=1,session='a'),dict(seconds=0,session='a'),dict(seconds=float('nan'),session='a'),
                  dict(layout='other'),dict(layout='focus',fast=True),dict(value_ms=199),dict(value_ms=True),
                  dict(value_enabled=1),dict(exposure=dict(camera='foo'))]:
            with self.assertRaises(ValueError):s.update(self.mon,p)
        s.CAPS['gpu_ready']=False
        self.assertFalse(s.snapshot(self.mon)['value_writable'])
        with self.assertRaises(RuntimeError):s.update(self.mon,dict(value_enabled=True))

    def test_value_failure_preserves_preferences(self):
        s.update(self.mon,dict(value_enabled=True))
        s.failed(self.mon)
        s.apply_value(self.mon,s.config())
        self.assertFalse(self.mon.enabled.is_set())
        self.assertTrue(s.config()['value_enabled'])

    def test_compat_writes_only_the_current_session(self):
        p=s.STORE.with_name('contract.json')
        s.CAPS['compat']=p
        s.save(p,dict(archive_session='a',extra=9))
        s.update(self.mon,dict(session='a',seconds=3))
        self.assertEqual(s.read(p)['request_interval_seconds'],3)
        self.assertEqual(s.read(p)['extra'],9)
        s.save(p,dict(archive_session='b'))
        s.mirror(s.config())
        self.assertEqual(s.read(p),dict(archive_session='b'))


if __name__ == '__main__':
    unittest.main()
