"""Explicit global-route-guided PPO deployment; final-goal termination stays unchanged."""
import argparse,signal,math
import numpy as np
from office_nav.envs.base import FactoryMap,TASKS
import rclpy
from rclpy.signals import SignalHandlerOptions
from office_nav.policies.ros_runner import Runner
from office_nav.envs.route_guided import task_route
from atomlib.pathutil import polyline_lookahead

class GuidedRunner(Runner):
    def __init__(self,args):
        super().__init__(args)
        self.static_map=FactoryMap.from_yaml(str(TASKS/"office.yaml"))
        self.set_route(getattr(args,'route_kind','full'))
    def set_route(self,kind):
        self.route=task_route(self.args.start_world[:2],self.args.goal_world,route_kind=kind)
        self.initialized=False
    def observation_scan(self):
        return np.minimum(self.scan,self.static_map.raycast(*self.pose))
    def observation_target(self):
        return polyline_lookahead(self.route,*self.pose[:2],.6)

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--goal-world',type=float,nargs=2,required=True);p.add_argument('--start-world',type=float,nargs=3,required=True);p.add_argument('--timeout',type=float,default=240);p.add_argument('--trace');p.add_argument('--route-kind',choices=['full','local'],default='full');args=p.parse_args()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    def interrupt(sig,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGINT,interrupt);signal.signal(signal.SIGTERM,interrupt)
    node=GuidedRunner(args)
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        node.stop()
        if node.trace:node.trace.close()
        node.destroy_node();rclpy.shutdown()
if __name__=='__main__':main()
