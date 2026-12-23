import os,sys,subprocess,time,math
os.environ['ROS_DOMAIN_ID']='143'
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from rosgraph_msgs.msg import Clock

model=sys.argv[1]
p=subprocess.Popen([sys.executable,'-m','office_nav.policies.guided_runner','--model',model,'--start-world','3.2','-14.3','98.4','--goal-world','1.6','-3.46'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
rclpy.init();n=rclpy.create_node('student3_contract_test')
clock=n.create_publisher(Clock,'/clock',10);scan=n.create_publisher(LaserScan,'/scan',10);odom=n.create_publisher(Odometry,'/odom',10)
commands=[];sub=n.create_subscription(Twist,'/cmd_vel',lambda m:commands.append((m.linear.x,m.angular.z)),10)
try:
    start=time.monotonic();i=0
    while time.monotonic()-start<12:
        c=Clock();c.clock.sec=i//10;c.clock.nanosec=(i%10)*100000000
        s=LaserScan();s.header.frame_id='lidar_link';s.header.stamp=c.clock;s.angle_min=-math.pi;s.angle_increment=math.pi/180;s.range_min=.05;s.range_max=30.;s.ranges=[2.]*360
        o=Odometry();o.pose.pose.orientation.w=1.;o.header.stamp=c.clock
        clock.publish(c);scan.publish(s);odom.publish(o)
        rclpy.spin_once(n,timeout_sec=.05);time.sleep(.05);i+=1
    assert len(commands)>5,(len(commands),p.poll())
    assert all(-1e-6<=v<=.150001 and abs(w)<=.800001 for v,w in commands)
    start=time.monotonic()
    while time.monotonic()-start<3:rclpy.spin_once(n,timeout_sec=.1)
    assert commands[-1]==(0.,0.),commands[-1]
    print('ROS_CONTRACT_PASS',model,'commands',len(commands),'stale-data stop',commands[-1],flush=True)
finally:
    n.destroy_node();rclpy.shutdown();p.terminate()
    try:out=p.communicate(timeout=5)[0]
    except subprocess.TimeoutExpired:p.kill();out=p.communicate()[0]
    print(out[-1000:])
