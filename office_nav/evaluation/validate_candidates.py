from office_nav.compat import load_policy
import argparse,json,numpy as np,torch
from pathlib import Path
from office_nav.training import train_guided
from stable_baselines3 import PPO

def tasks(seed,n):
 rng=np.random.default_rng(seed);out=[]
 for kind in ['T0','T1','T2']:
  for i in range(n):
   if kind=='T0':sx,sy=3.2+rng.uniform(-.04,.04),-14.3+rng.uniform(-.04,.04);gx,gy=1.6,-3.46;yaw=rng.uniform(80,170);phase=0.;mode='park_east';limit=2400
   else:sx,sy=1.11+rng.uniform(-.04,.04),-11.26+rng.uniform(-.03,.03);gx,gy=1.11+rng.uniform(-.04,.04),-9.81+rng.uniform(-.03,.03);yaw=rng.uniform(85,95);phase=rng.uniform(.435,.47) if kind=='T1' else rng.uniform(.17,.36);mode='timeline';limit=400
   out.append(dict(id=f'{kind}-V{i}',start_x=sx,start_y=sy,goal_x=gx,goal_y=gy,yaw_deg=yaw,cart_mode=mode,phase=phase,seed=seed+i,max_steps=limit))
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--out',required=True);p.add_argument('--frames',type=int,required=True);p.add_argument('--seed',type=int,default=91001);p.add_argument('--n',type=int,default=4);a=p.parse_args();torch.set_num_threads(1)
 model=load_policy(a.model,device='cpu');ts=tasks(a.seed,a.n);rows=train_guided.evaluate(model,a.frames,ts)
 per=[sum(r['success'] for r in rows if r['task'].startswith(t)) for t in ['T0','T1','T2']]
 result=dict(model=a.model,frames=a.frames,tasks=ts,results=rows,score=[min(per),sum(per),-sum(r['collision'] for r in rows)],per_task=per)
 Path(a.out).write_text(json.dumps(result,indent=2));print(a.model,per,flush=True)
