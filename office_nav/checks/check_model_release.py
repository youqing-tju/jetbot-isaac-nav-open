from office_nav.compat import load_policy
from pathlib import Path
import numpy as np,torch
from stable_baselines3 import PPO
from office_nav.envs.base import velocity,fixed_tasks
from office_nav.envs.route_guided import GuidedEnv
from office_nav.paths import DATA_ROOT
root=DATA_ROOT;torch.set_num_threads(1)
for f in [1,4]:
 m=load_policy(root/f'release_1109/ppo_f{f}.zip',device='cpu')
 assert m.observation_space.shape==(365*f,)
 e=GuidedEnv(f,task=fixed_tasks()[0]);o,_=e.reset(seed=1)
 for _ in range(30):
  a,_=m.predict(o,deterministic=True);v,w=velocity(a);assert 0<=v<=.15 and abs(w)<=.8
  o,_,d,t,_=e.step(a);assert np.isfinite(o).all()
  if d or t:break
 if f==4:
  weights=m.policy.mlp_extractor.policy_net[0].weight.detach().numpy();history_norm=float(np.linalg.norm(weights[:,:1095]));assert history_norm>0
  print('four_frame_history_weight_norm',history_norm)
 e.close()
print('RELEASE_CONTRACT_PASS')
