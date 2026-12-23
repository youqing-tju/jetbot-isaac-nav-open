import numpy as np
from office_nav.envs.route_guided import GuidedEnv
class BalancedEnv(GuidedEnv):
    def __init__(self,*args,family=None,**kwargs):
        self.training_family=family
        super().__init__(*args,**kwargs)
    def step(self,action):
        obs,reward,done,trunc,info=super().step(action)
        front=float(np.min(self._raw[160:201])*12.)
        penalty=.25*float(np.clip((.35-front)/.23,0,1))*info['command_v']/.15
        info['risk_penalty']=penalty
        return obs,float(reward-penalty),done,trunc,info
