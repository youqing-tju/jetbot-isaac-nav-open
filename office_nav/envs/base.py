"""Student 3: matched Office PPO training and deployment preprocessing."""
import csv,json,math,os,sys
from pathlib import Path
from collections import deque
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from numba import njit

from office_nav.paths import REPO, DATA_ROOT
ROOT=DATA_ROOT
TASKS=REPO/'office_tasks'
sys.path.insert(0,str(REPO))
from office_tasks.run_checks import TaskEnv
from rl2d.factory2d import FactoryMap
from atomlib.obs import wrap
CONFIG=json.loads((REPO/'scenes'/'c_office_config.json').read_text(encoding='utf-8'))
ROUTE=np.asarray(CONFIG['route'],dtype=np.float64)
ARC=np.r_[0,np.cumsum(np.linalg.norm(np.diff(ROUTE,axis=0),axis=1))]

@njit(cache=True)
def fast_rays(occ,res,ox,oy,x,y,yaw,rmin=.05,rmax=12.):
    result=np.full(360,np.inf,dtype=np.float32)
    distances=np.arange(rmin,rmax,res*.4,dtype=np.float32)
    for b in range(360):
        angle=yaw-math.pi+b*2*math.pi/360
        dx,dy=math.cos(angle),math.sin(angle)
        for dist in distances:
            c,r=int((x+dx*dist-ox)/res),int((y+dy*dist-oy)/res)
            if c<0 or r<0 or c>=occ.shape[1] or r>=occ.shape[0] or occ[r,c]:
                result[b]=dist
                break
    return result

ORIGINAL_RAYCAST=FactoryMap.raycast
def raycast(self,x,y,yaw,rmin=.05,rmax=12.):
    return fast_rays(self.occ,self.resolution,*self.grid.origin,x,y,yaw,rmin,rmax)
FactoryMap.raycast=raycast

def encode(ranges,pose,goal,v,w):
    out=np.empty(365,dtype=np.float32)
    a=np.asarray(ranges,dtype=np.float32)
    if a.shape!=(360,):raise ValueError('Expected resampled 360-beam scan, -pi..pi CCW')
    out[:360]=np.clip(np.where(np.isfinite(a),a,12.),0,12.)/12.
    dx,dy=goal[0]-pose[0],goal[1]-pose[1]
    angle=wrap(math.atan2(dy,dx)-pose[2])
    out[360:]=[min(math.hypot(dx,dy),12.)/12.,math.sin(angle),math.cos(angle),np.clip(v/.15,0,1),np.clip(w/.8,-1,1)]
    return out

def velocity(action):
    a=np.clip(np.asarray(action),-1,1)
    return float((a[0]+1)*.075),float(a[1]*.8)

class History:
    def __init__(self,k):self.k=k;self.frames=deque(maxlen=k)
    def reset(self,obs):
        self.frames.clear()
        for _ in range(self.k):self.frames.append(obs.copy())
        return np.concatenate(self.frames)
    def push(self,obs):self.frames.append(obs.copy());return np.concatenate(self.frames)

def route_point(s):
    i=min(int(np.searchsorted(ARC,s,side='right')-1),len(ROUTE)-2)
    t=(s-ARC[i])/(ARC[i+1]-ARC[i]);p=ROUTE[i]*(1-t)+ROUTE[i+1]*t
    d=ROUTE[i+1]-ROUTE[i]
    return p,math.atan2(d[1],d[0])

def base_task():
    return dict(id='train',start_x=1.11,start_y=-11.3,yaw_deg=90,goal_x=1.11,goal_y=-9.8,cart_mode='timeline',phase=0.,seed=1,max_steps=600)

class OfficeEnv(TaskEnv):
    def __init__(self,frames=1,task=None,seed=0):
        self.training=task is None
        self.sample_rng=np.random.default_rng(seed)
        self.history=History(frames)
        super().__init__(dict(task) if task else base_task())
        self.action_space=spaces.Box(-1.,1.,shape=(2,),dtype=np.float32)
        low=np.zeros(365,dtype=np.float32);low[361:363]=-1;low[364]=-1
        self.observation_space=spaces.Box(np.tile(low,frames),np.ones(365*frames,dtype=np.float32))
        self._raw=None
    def _fixed(self):
        return self.base_map,[],self.start,(float(self.task['goal_x']),float(self.task['goal_y']))
    def _observe(self):
        # Matched deployment contract: world pose or an aligned localization pose.
        ranges=self._obs_map().raycast(*self.pose)
        finite=ranges[np.isfinite(ranges)]
        self._last_scan_min=float(finite.min()) if len(finite) else math.inf
        self._raw=encode(ranges,self.pose,self.goal,self.v,self.w)
        return self._raw
    def reset(self,*,seed=None,options=None):
        if seed is not None:self.sample_rng=np.random.default_rng(seed)
        if self.training:
            rng=self.sample_rng
            for _ in range(200):
                if rng.random()<.50:
                    sx=1.11+rng.uniform(-.12,.12);sy=rng.uniform(-11.8,-11.05)
                    gx=1.11+rng.uniform(-.15,.15);gy=rng.uniform(-10.,-9.5)
                    yaw=math.pi/2+rng.uniform(-.55,.55)
                    mode='timeline';phase=float(rng.uniform(0,1))
                else:
                    a=float(rng.uniform(0,ARC[-1]-.5))
                    b=min(ARC[-1],a+rng.uniform(.5,5.))
                    if rng.random()<.20:a=0.;b=ARC[-1]
                    p,angle=route_point(a);q,_=route_point(b)
                    sx,sy=p+rng.uniform(-.06,.06,2);gx,gy=q
                    yaw=angle+rng.uniform(-.7,.7);mode='park_east';phase=0.
                if self.base_map.is_free(sx,sy,.15) and self.base_map.is_free(gx,gy,.15):break
            else:raise RuntimeError('No safe training start/goal')
            self.task=dict(id='train',start_x=sx,start_y=sy,yaw_deg=math.degrees(yaw),goal_x=gx,goal_y=gy,cart_mode=mode,phase=phase,seed=0,max_steps=2400 if math.hypot(gx-sx,gy-sy)>5 else 700)
        self.start=(float(self.task['start_x']),float(self.task['start_y']),math.radians(float(self.task['yaw_deg'])))
        self.phase=float(self.task['phase']);self.max_steps=int(self.task['max_steps'])
        obs,info=super().reset(seed=seed,options=options)
        self.reward_previous=info['dist_to_goal'];self.last_w=0.;self.return_sum=0.
        return self.history.reset(obs),info
    def step(self,action):
        v,w=velocity(action)
        obs,_,done,truncated,info=super().step((v,w))
        reward=5*(self.reward_previous-info['dist_to_goal'])-.01-.01*abs(w-self.last_w)
        if info['success']:reward+=30.
        if info['collision']:reward-=20.
        self.reward_previous=info['dist_to_goal'];self.last_w=w
        self.return_sum+=reward
        info['command_v']=v;info['command_w']=w
        return self.history.push(obs),float(reward),done,truncated,info

def fixed_tasks():
    with (TASKS/'tasks.csv').open() as f:return list(csv.DictReader(f))
