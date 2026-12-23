"""Migration regression: unchanged navigation behavior and old policy loading.

Fixtures are six traces and a tiny synthetic, untrained model captured from
5d463b7 before renaming; they are not the delivered Office model weights.
"""
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

FIXTURES = Path(__file__).parent / 'fixtures'
BASELINE = json.loads((FIXTURES/'office_baseline.json').read_text(encoding='utf-8'))


class OfficeMigrationTest(unittest.TestCase):
    def test_environment_traces_match_original_delivery(self):
        from office_nav.envs.base import fixed_tasks
        from office_nav.envs.route_guided import GuidedEnv
        for frames in (1, 4):
            for task in (fixed_tasks()[0], fixed_tasks()[5], fixed_tasks()[10]):
                with self.subTest(frames=frames, task=task['id']):
                    env=GuidedEnv(frames,task=task)
                    obs,_=env.reset(seed=7)
                    digest=hashlib.sha256(obs.tobytes());rows=[]
                    for i in range(35):
                        action=np.array([.3,np.sin(i*.2)*.5],dtype=np.float32)
                        obs,reward,done,trunc,info=env.step(action)
                        digest.update(obs.tobytes())
                        rows.append([float(reward),bool(done),bool(trunc),float(info['command_v']),float(info['command_w'])])
                        if done or trunc:break
                    expected=BASELINE[f'{frames}:{task["id"]}']
                    self.assertEqual(digest.hexdigest(),expected['hash'])
                    self.assertEqual(rows,expected['rows'])
                    env.close()

    def test_original_module_policy_archive_still_loads(self):
        from office_nav.compat import load_policy
        from office_nav.envs.base import fixed_tasks
        from office_nav.envs.route_guided import GuidedEnv
        model=load_policy(FIXTURES/'office_legacy_policy.zip',device='cpu')
        env=GuidedEnv(1,task=fixed_tasks()[0]);obs,_=env.reset(seed=7)
        action,_=model.predict(obs,deterministic=True)
        np.testing.assert_allclose(action,BASELINE['legacy_action'],rtol=0,atol=1e-7)
        env.close()

    def test_training_modules_have_package_imports(self):
        for name in ('train_initial','train_geodesic','train_guided','train_balanced','train_transfer'):
            self.assertTrue(callable(importlib.import_module('office_nav.training.'+name).main))

    def test_data_directory_is_explicitly_configurable(self):
        with tempfile.TemporaryDirectory() as d:
            env=dict(os.environ,JETBOT_OFFICE_DATA=d)
            out=subprocess.check_output([sys.executable,'-X','utf8','-c',
                'from office_nav.paths import DATA_ROOT; print(DATA_ROOT)'],env=env,text=True)
            self.assertEqual(Path(out.strip()),Path(d))


if __name__=='__main__':unittest.main()
