from office_nav.compat import load_policy
import argparse,csv,json,time,hashlib,os
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from office_nav.envs.base import fixed_tasks,ROOT
from office_nav.envs.geodesic import SquashedPolicy
from office_nav.envs.balanced import BalancedEnv as OfficeEnv

def evaluate(model,frames,tasks,output=None):
    rows=[]
    for task in tasks:
        env=OfficeEnv(frames,task=task)
        obs,info=env.reset(seed=int(task['seed']))
        trace=[];ret=0.;minimum=12.;waiting=0
        while True:
            action,_=model.predict(obs,deterministic=True)
            obs,reward,done,timeout,info=env.step(action)
            ret+=reward;minimum=min(minimum,info['scan_min'])
            waiting+=int(info['command_v']<.02)
            trace.append([info['steps'],*info['pose_map'],info['command_v'],info['command_w'],info['scan_min'],reward])
            if done or timeout:break
        row=dict(task=task['id'],success=bool(info['success']),collision=bool(info['collision']),timeout=bool(timeout),sim_seconds=info['steps']*.1,wait_seconds=waiting*.1,travelled=info['travelled'],end_error=info['dist_to_goal'],min_scan=minimum,reward=ret)
        rows.append(row)
        if output:
            output.mkdir(parents=True,exist_ok=True)
            with (output/(task['id']+'.csv')).open('w') as f:
                w=csv.writer(f);w.writerow(['step','x','y','yaw','v','w','scan_min','reward']);w.writerows(trace)
        env.close()
    if output:
        (output/'results.json').write_text(json.dumps(rows,indent=2))
        with (output/'summary.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    return rows

def validation_tasks():
    return json.loads((Path(__file__).resolve().parents[1]/'configs'/'validation_tasks.json').read_text(encoding='utf-8'))

class Checkpoint(BaseCallback):
    def __init__(self,folder,frames,interval):
        super().__init__();self.folder=folder;self.frames=frames;self.interval=interval;self.next=interval;self.best=(-1,-1e30);self.tasks=validation_tasks();self.start=time.monotonic()
    def save_eval(self):
        self.model.save(self.folder/'latest.tmp')
        os.replace(self.folder/'latest.tmp',self.folder/'latest.zip')
        rows=evaluate(self.model,self.frames,self.tasks)
        score=(sum(r['success'] for r in rows),float(np.mean([r['reward'] for r in rows])))
        if score>self.best:
            self.best=score;self.model.save(self.folder/'best.tmp');os.replace(self.folder/'best.tmp',self.folder/'best.zip')
        item=dict(steps=self.num_timesteps,wall_seconds=time.monotonic()-self.start,validation_success=score[0],validation_episodes=len(rows),validation_mean_reward=score[1],best=list(self.best))
        with (self.folder/'validation.jsonl').open('a') as f:f.write(json.dumps(item)+'\n')
        (self.folder/'status.json').write_text(json.dumps(item,indent=2));print(item,flush=True)
    def _on_step(self):
        if self.num_timesteps>=self.next:self.save_eval();self.next+=self.interval
        return True

def make_env(frames,seed,index,folder):
    def create():return Monitor(OfficeEnv(frames,seed=seed*100+index,family='dynamic' if index%2 else 'static'),str(folder/f'episodes_{index}.csv'),info_keywords=('success','collision'))
    return create

def main():
    p=argparse.ArgumentParser();p.add_argument('--frames',type=int,choices=[1,4],required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--steps',type=int,default=1048576);p.add_argument('--out',type=Path,required=True);p.add_argument('--envs',type=int,default=4);p.add_argument('--evaluate',type=Path);args=p.parse_args()
    torch.set_num_threads(1)
    if args.evaluate:
        m=load_policy(args.evaluate,device='cpu');print(evaluate(m,args.frames,fixed_tasks(),args.out));return
    args.out.mkdir(parents=True,exist_ok=False)
    config=dict(frames=args.frames,seed=args.seed,total_timesteps=args.steps,n_envs=args.envs,n_steps=512,batch_size=256,n_epochs=10,learning_rate=.0003,gamma=.995,gae_lambda=.95,clip_range=.2,ent_coef=.005,net_arch=[128,128],normalization='scan/rho 12 m; v/.15; w/.8',action='normalized [-1,1] -> v=(a0+1)*.075,w=a1*.8',reward='8*static_geodesic_progress-.015-.01*abs(delta_w)+40*success-25*collision-10*timeout',localization='world pose, no synthetic drift',dt=.1,reverse=False)
    (args.out/'config.json').write_text(json.dumps(config,indent=2))
    vec=SubprocVecEnv([make_env(args.frames,args.seed,i,args.out) for i in range(args.envs)],start_method='spawn')
    model=PPO(SquashedPolicy,vec,seed=args.seed,device='cpu',n_steps=512,batch_size=256,n_epochs=10,learning_rate=.0003,gamma=.995,gae_lambda=.95,clip_range=.2,ent_coef=.005,policy_kwargs={'net_arch':dict(pi=[128,128],vf=[128,128])},verbose=0)
    parent=ROOT/'runs'/f'balanced_f1_s{args.seed}'/'best.zip'
    baseline=load_policy(parent,device='cpu')
    source=baseline.policy.state_dict();target=model.policy.state_dict()
    for name,value in target.items():
        if source[name].shape==value.shape:target[name]=source[name].clone()
        elif name in ['mlp_extractor.policy_net.0.weight','mlp_extractor.value_net.0.weight']:
            value.zero_();value[:,-365:]=source[name];target[name]=value
        else:raise RuntimeError('Unexpected transfer shape '+name)
    model.policy.load_state_dict(target)
    model.learning_rate=.0001;model.lr_schedule=lambda _: .0001
    model.clip_range=lambda _: .1;model.target_kl=.015;model.ent_coef=.001;model.n_epochs=5
    model.set_random_seed(args.seed)
    config.update(mode='global route plus PPO local control',initialization='same single-frame parent; older-frame input weights initialized to zero',learning_rate=.0001,clip_range=.1,target_kl=.015,n_epochs=5,ent_coef=.001,training_balance='2 static and 2 dynamic environments',parent_model=str(parent),parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
    (args.out/'config.json').write_text(json.dumps(config,indent=2))
    model.set_logger(configure(str(args.out),['csv']))
    callback=Checkpoint(args.out,args.frames,min(65536,args.steps))
    start=time.monotonic();model.learn(total_timesteps=args.steps,callback=callback,log_interval=1);model.save(args.out/'final');callback.save_eval();vec.close()
    best=load_policy(args.out/'best.zip',device='cpu')
    rows=evaluate(best,args.frames,fixed_tasks(),args.out/'heldout') if args.steps>=100000 else []
    (args.out/'completion.json').write_text(json.dumps(dict(actual_steps=model.num_timesteps,wall_seconds=time.monotonic()-start,heldout_success=sum(r['success'] for r in rows),heldout_count=len(rows),selected_by='validation success, then mean reward; original 15 tasks are regression tests after v1 diagnosis'),indent=2))
    print('TRAINING_COMPLETE',args.out,flush=True)
if __name__=='__main__':main()
