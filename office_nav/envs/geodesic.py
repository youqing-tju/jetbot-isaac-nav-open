"""V2: obstacle-aware training progress; unchanged sensor/goal observation contract."""
import heapq,math
from collections import OrderedDict
import numpy as np
from numba import njit
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.distributions import SquashedDiagGaussianDistribution
from office_nav.envs.base import OfficeEnv,ROUTE,ARC,route_point

class SquashedPolicy(ActorCriticPolicy):
    def _build(self,lr_schedule):
        self.action_dist=SquashedDiagGaussianDistribution(int(np.prod(self.action_space.shape)))
        super()._build(lr_schedule)

@njit(cache=True)
def distance_field(blocked,gr,gc,res):
    h,w=blocked.shape
    dist=np.full((h,w),np.inf)
    dist[gr,gc]=0.
    heap=[(0.,gr*w+gc)]
    while heap:
        value,index=heapq.heappop(heap);r=index//w;c=index%w
        if value>dist[r,c]:continue
        for dr in range(-1,2):
            for dc in range(-1,2):
                if dr==0 and dc==0:continue
                rr,cc=r+dr,c+dc
                if rr<0 or cc<0 or rr>=h or cc>=w or blocked[rr,cc]:continue
                if dr and dc and (blocked[r,cc] or blocked[rr,c]):continue
                nv=value+res*(math.sqrt(2) if dr and dc else 1.)
                if nv<dist[rr,cc]:dist[rr,cc]=nv;heapq.heappush(heap,(nv,rr*w+cc))
    return dist

class OfficeV2(OfficeEnv):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.blocked=self.base_map.grid.inflated(.13)
        self.fields=OrderedDict();self.training_mode=self.training
    def potential(self,xy):
        g=self.base_map.grid;c,r=g.world_to_cell(*xy);c-=.5;r-=.5
        c0,r0=math.floor(c),math.floor(r);fx,fy=c-c0,r-r0
        total=weight=0.
        for dr,wy in [(0,1-fy),(1,fy)]:
            for dc,wx in [(0,1-fx),(1,fx)]:
                rr,cc=r0+dr,c0+dc
                if 0<=rr<self.field.shape[0] and 0<=cc<self.field.shape[1] and np.isfinite(self.field[rr,cc]):
                    total+=self.field[rr,cc]*wx*wy;weight+=wx*wy
        return total/weight if weight>1e-8 else self.previous_potential
    def reset(self,*,seed=None,options=None):
        if seed is not None:self.sample_rng=np.random.default_rng(seed)
        if self.training_mode:
            rng=self.sample_rng
            for _ in range(200):
                kind=rng.random()
                if getattr(self,"training_family",None)=="dynamic":kind=rng.uniform(0,.349)
                elif getattr(self,"training_family",None)=="static":kind=rng.uniform(.35,1.)
                if kind<.35:
                    sx=1.11+rng.uniform(-.12,.12);sy=rng.uniform(-11.8,-11.05)
                    gx=1.11+rng.uniform(-.12,.12);gy=rng.uniform(-10.,-9.5)
                    yaw=math.pi/2+rng.uniform(-.55,.55);mode='timeline';phase=rng.uniform(.16,.40) if getattr(self,'training_family',None)=='dynamic' and rng.random()<.6 else rng.random()
                else:
                    if kind<.65:a=rng.uniform(0,.25);b=ARC[-1]
                    else:a=rng.uniform(0,ARC[-1]-.5);b=min(ARC[-1],a+rng.uniform(.7,7.))
                    p,angle=route_point(a);q,_=route_point(b)
                    sx,sy=p+rng.uniform(-.06,.06,2);gx,gy=q
                    yaw=angle+rng.uniform(-1.,1.);mode='park_east';phase=0.
                if self.base_map.is_free(sx,sy,.15) and self.base_map.is_free(gx,gy,.15):break
            self.task=dict(id='train_v2',start_x=sx,start_y=sy,yaw_deg=math.degrees(yaw),goal_x=gx,goal_y=gy,cart_mode=mode,phase=float(phase),seed=0,max_steps=2400 if math.hypot(gx-sx,gy-sy)>5 else 900)
        self.training=False
        obs,info=super().reset(seed=seed,options=options)
        c,r=self.base_map.grid.world_to_cell(*self.goal);c,r=int(c),int(r)
        if self.blocked[r,c]:
            candidates=[(dx*dx+dy*dy,r+dy,c+dx) for dy in range(-4,5) for dx in range(-4,5) if 0<=r+dy<self.blocked.shape[0] and 0<=c+dx<self.blocked.shape[1] and not self.blocked[r+dy,c+dx]]
            _,r,c=min(candidates)
        key=(r,c)
        if key not in self.fields:
            self.fields[key]=distance_field(self.blocked,r,c,self.base_map.resolution)
            if len(self.fields)>24:self.fields.popitem(last=False)
        self.field=self.fields[key];self.previous_potential=50.;self.previous_potential=self.potential(self.pose[:2]);self.last_v2_w=0.
        self.return_sum=0.
        return obs,info
    def step(self,action):
        obs,_,done,trunc,info=super().step(action)
        potential=self.potential(self.pose[:2]);delta=np.clip(self.previous_potential-potential,-.1,.1)
        reward=8*delta-.015-.01*abs(info['command_w']-self.last_v2_w)
        if info['success']:reward+=40.
        if info['collision']:reward-=25.
        if trunc:reward-=10.
        self.previous_potential=potential;self.last_v2_w=info['command_w']
        info['geodesic_distance']=potential
        return obs,float(reward),done,trunc,info
