"""Global route supplies a local goal; all velocity commands remain PPO outputs."""
import math,numpy as np
from office_nav.envs.geodesic import OfficeV2
from office_nav.envs.base import ROUTE,ARC,encode
from atomlib.pathutil import polyline_lookahead

def projection(point):
    a=ROUTE[:-1];b=ROUTE[1:];ab=b-a
    t=np.clip(((np.asarray(point)-a)*ab).sum(1)/(ab*ab).sum(1),0,1)
    q=a+t[:,None]*ab;i=int(np.argmin(np.linalg.norm(q-np.asarray(point),axis=1)))
    return ARC[i]+t[i]*(ARC[i+1]-ARC[i])

def task_route(start,goal,mode=None,route_kind=None):
    """Select a route independently from the obstacle/cart behavior."""
    kind=route_kind or ('full' if mode=='park_east' else 'local')
    if kind!='full':return np.array([start,goal],dtype=float)
    sa,sg=projection(start),projection(goal)
    if sg<=sa:return np.array([start,goal],dtype=float)
    return np.vstack([start,ROUTE[(ARC>sa+.05)&(ARC<sg-.05)],goal])

class GuidedEnv(OfficeV2):
    def __init__(self,*args,**kwargs):
        self.guided_path=None
        super().__init__(*args,**kwargs)
    def reset(self,**kwargs):
        self.guided_path=None
        obs,info=super().reset(**kwargs)
        route_kind=self.task.get('route_kind')
        self.guided_path=task_route(self.pose[:2],self.goal,self.task['cart_mode'],route_kind)
        return self.history.reset(self._observe()),info
    def _observe(self):
        ranges=self._obs_map().raycast(*self.pose)
        finite=ranges[np.isfinite(ranges)];self._last_scan_min=float(finite.min()) if len(finite) else math.inf
        target=self.goal if self.guided_path is None else polyline_lookahead(self.guided_path,*self.pose[:2],.6)
        self._raw=encode(ranges,self.pose,target,self.v,self.w)
        return self._raw
