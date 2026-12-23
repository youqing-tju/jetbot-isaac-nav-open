"""Office PPO ROS2 inference. Explicit world/odom alignment and fail-stop checks."""
import argparse,math,time,signal,json
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from rosgraph_msgs.msg import Clock
from stable_baselines3 import PPO
from rclpy.signals import SignalHandlerOptions
from office_nav.envs.base import encode,velocity,History,wrap
from office_nav.compat import load_policy
from office_nav.policies.input_guard import FAULT_GRACE_S, input_fault, resample_scan

class Runner(Node):
    def __init__(self,args):
        super().__init__('office_ppo_policy')
        self.args=args;self.model=load_policy(args.model,device='cpu')
        self.k=self.model.observation_space.shape[0]//365
        self.hist=History(self.k);self.initialized=False;self.pose=None;self.scan=None;self.align=None
        self.now=0.;self.last_tick=None;self.begin=None;self.finished=False
        self.odom_wall=self.scan_wall=self.clock_wall=0.;self.odom_stamp=self.scan_stamp=0.;self.v=self.w=0.
        self.invalid_inputs=set();self.fault_since=None;self.result_reason=None;self.result=None
        self.trace=open(args.trace,'w') if args.trace else None
        self.pub=self.create_publisher(Twist,'/cmd_vel',10)
        self.create_subscription(Odometry,'/odom',self.on_odom,qos_profile_sensor_data)
        self.create_subscription(LaserScan,'/scan',self.on_scan,qos_profile_sensor_data)
        self.create_subscription(Clock,'/clock',self.on_clock,qos_profile_sensor_data)
        self.create_timer(.02,self.tick)
    def stop(self):self.pub.publish(Twist());self.initialized=False
    def finish(self,reason,**details):
        self.stop();self.finished=True;self.result_reason=reason
        result=dict(reason=reason,sim_seconds=None if self.begin is None else self.now-self.begin,pose=self.pose,**details)
        self.result=result
        if self.args.trace:
            with open(self.args.trace+'.result.json','w') as f:json.dump(result,f,indent=2)
        self.get_logger().info(json.dumps(result))
        return result
    def on_clock(self,m):
        t=m.clock.sec+m.clock.nanosec*1e-9
        if t<self.now:
            self.stop();self.align=None;self.begin=None;self.last_tick=None
            self.pose=None;self.scan=None;self.odom_stamp=self.scan_stamp=0.
            self.odom_wall=self.scan_wall=0.;self.invalid_inputs.clear();self.fault_since=None
        self.now=t;self.clock_wall=time.monotonic()
    def on_odom(self,m):
        stamp=m.header.stamp.sec+m.header.stamp.nanosec*1e-9
        if stamp<getattr(self,'minimum_stamp',0.):return
        p=m.pose.pose.position;q=m.pose.pose.orientation
        if not all(math.isfinite(v) for v in [p.x,p.y,q.x,q.y,q.z,q.w]):
            self.stop();self.pose=None;self.align=None;self.invalid_inputs.add('odom_invalid');return
        self.invalid_inputs.discard('odom_invalid')
        yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        if self.align is None:self.align=(p.x,p.y,math.radians(self.args.start_world[2])-yaw)
        x0,y0,a=self.align;c,s=math.cos(a),math.sin(a)
        self.pose=(self.args.start_world[0]+c*(p.x-x0)-s*(p.y-y0),self.args.start_world[1]+s*(p.x-x0)+c*(p.y-y0),wrap(yaw+a))
        self.v=m.twist.twist.linear.x;self.w=m.twist.twist.angular.z
        self.odom_stamp=stamp;self.odom_wall=time.monotonic()
    def on_scan(self,m):
        stamp=m.header.stamp.sec+m.header.stamp.nanosec*1e-9
        if stamp<getattr(self,'minimum_stamp',0.):return
        try:
            data=resample_scan(m)
        except ValueError as exc:
            self.stop();self.scan=None;self.invalid_inputs.add(str(exc));return
        self.invalid_inputs.discard('scan_contract')
        self.invalid_inputs.discard('scan_empty_or_incomplete')
        self.invalid_inputs.discard('scan_nonfinite')
        self.scan=data;self.scan_stamp=stamp;self.scan_wall=time.monotonic()
    def observation_scan(self):
        return self.scan
    def observation_target(self):
        return self.args.goal_world
    def tick(self):
        wall=time.monotonic()
        if self.finished:return
        if min(self.clock_wall,self.scan_wall,self.odom_wall)==0:return
        fault=input_fault(self.now,wall,clock_wall=self.clock_wall,odom_wall=self.odom_wall,
                          scan_wall=self.scan_wall,odom_stamp=self.odom_stamp,
                          scan_stamp=self.scan_stamp,invalid_inputs=self.invalid_inputs)
        if self.pose is None or self.scan is None:
            fault=fault or 'sensor_missing'
        if fault:
            self.stop()
            if self.fault_since is None:self.fault_since=wall
            if wall-self.fault_since>=FAULT_GRACE_S:self.finish('sensor_lost',fault=fault)
            return
        self.fault_since=None
        if self.last_tick is not None and self.now-self.last_tick<.099:return
        self.last_tick=self.now
        if self.begin is None:self.begin=self.now
        distance=math.dist(self.pose[:2],self.args.goal_world)
        if distance<.2:
            self.finish('success',distance=distance);return
        if self.now-self.begin>=self.args.timeout:
            self.finish('timeout',distance=distance);return
        o=encode(self.observation_scan(),self.pose,self.observation_target(),self.v,self.w)
        history=self.hist.push(o) if self.initialized else self.hist.reset(o);self.initialized=True
        a,_=self.model.predict(history,deterministic=True);v,w=velocity(a)
        m=Twist();m.linear.x=v;m.angular.z=w;self.pub.publish(m)
        if self.trace:
            self.trace.write(json.dumps(dict(time=self.now,pose=self.pose,v=v,w=w,scan_min=float(np.min(self.scan)),policy_scan_min=float(np.min(self.observation_scan())),measured_v=self.v,measured_w=self.w,local_goal=list(map(float,self.observation_target()))))+'\n');self.trace.flush()

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--goal-world',type=float,nargs=2,required=True);p.add_argument('--start-world',type=float,nargs=3,required=True,metavar=('X','Y','YAW_DEG'));p.add_argument('--timeout',type=float,default=240);p.add_argument('--trace');a=p.parse_args()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    def interrupt(signum,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGINT,interrupt);signal.signal(signal.SIGTERM,interrupt)
    n=Runner(a)
    try:rclpy.spin(n)
    except KeyboardInterrupt:pass
    finally:
        n.stop()
        if n.trace:n.trace.close()
        n.destroy_node();rclpy.shutdown()
if __name__=='__main__':main()
