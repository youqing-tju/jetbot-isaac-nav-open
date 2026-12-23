import time,math
import numpy as np
from stable_baselines3.common.env_checker import check_env
from office_nav.envs.base import *

def main():
    tasks=fixed_tasks()
    for k in (1,4):
        env=OfficeEnv(k,task=tasks[0]);check_env(env,warn=True)
        obs,info=env.reset(seed=7)
        assert obs.shape==(365*k,) and env.observation_space.contains(obs)
        if k==4:assert np.array_equal(obs[:365],obs[1095:])
        p=env.pose
        reference=ORIGINAL_RAYCAST(env.fmap,*p)
        accelerated=env.fmap.raycast(*p)
        assert np.array_equal(np.isfinite(reference),np.isfinite(accelerated))
        assert np.max(np.abs(reference[np.isfinite(reference)]-accelerated[np.isfinite(reference)]))<.021
        obs,_,_,_,info=env.step(np.array([1.,1.]))
        assert info['command_v']==.15 and info['command_w']==.8
        obs,_,_,_,info=env.step(np.array([-1.,0.]))
        assert info['command_v']==0
        env.close()
    env=OfficeEnv(4,seed=11)
    for seed in range(100):
        obs,info=env.reset(seed=1000+seed)
        assert env.observation_space.contains(obs)
        assert env.base_map.is_free(*env.pose[:2],.12)
    begin=time.monotonic();steps=3000
    for _ in range(steps):
        obs,_,done,trunc,_=env.step(env.action_space.sample())
        if done or trunc:env.reset()
    print('CONTRACT_PASS; sampled steps/sec',steps/(time.monotonic()-begin),flush=True)
if __name__=='__main__':main()
