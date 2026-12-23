"""End-to-end live measurements; optional bounded movement and guaranteed stop."""
import argparse, collections, hashlib, json, math, struct, time
import rclpy
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import LaserScan, PointCloud2
from nav_msgs.msg import OccupancyGrid, Odometry
from rosgraph_msgs.msg import Clock
from geometry_msgs.msg import Twist
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformListener

ap = argparse.ArgumentParser()
ap.add_argument('--seconds', type=float, default=30)
ap.add_argument('--move', action='store_true')
ap.add_argument('--output', required=True)
args = ap.parse_args()
rclpy.init()
n = rclpy.create_node('jetbot_chain_acceptance')
buf = Buffer()
listener = TransformListener(buf, n)
counts = collections.Counter()
parents = collections.defaultdict(set)
owners = collections.defaultdict(set)
scan_stamps, cloud_widths, map_dims, map_stamps, hashes, tf_errors = [], [], [], [], [], []
finite_values, odoms = [], []
clock = [0.]
last_scan = [None]

def cloud(m):
    counts['cloud'] += 1
    counts['cloud_nonempty'] += int(m.width > 0 and bool(m.data))
    cloud_widths.append(m.width)
def scan(m):
    counts['scan'] += 1
    vals = [float(v) for v in m.ranges if math.isfinite(v)]
    counts['scan_with_finite'] += bool(vals)
    counts['scan_negative_inf'] += sum(v == -math.inf for v in m.ranges)
    counts['scan_nan'] += sum(math.isnan(v) for v in m.ranges)
    counts['scan_out_of_range'] += sum(not m.range_min <= v <= m.range_max for v in vals)
    finite_values.extend(vals)
    scan_stamps.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
    last_scan[0] = m
def grid(m):
    counts['map'] += 1
    counts['map_valid'] += bool(m.info.width and m.info.height and m.data)
    map_dims.append([m.info.width, m.info.height])
    map_stamps.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
    hashes.append(hashlib.sha256(bytes((v+1) % 256 for v in m.data)).hexdigest())
def tf(m):
    for t in m.transforms:
        parents[t.child_frame_id].add(t.header.frame_id)

def odom(m):
    q = m.pose.pose.orientation
    yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
    odoms.append([m.pose.pose.position.x, m.pose.pose.position.y, yaw])

subs = [
 n.create_subscription(PointCloud2, '/point_cloud', cloud, qos_profile_sensor_data),
 n.create_subscription(LaserScan, '/scan', scan, qos_profile_sensor_data),
 n.create_subscription(OccupancyGrid, '/map', grid, QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)),
 n.create_subscription(Clock, '/clock', lambda m:clock.__setitem__(0,m.clock.sec+m.clock.nanosec*1e-9),qos_profile_sensor_data),
 n.create_subscription(TFMessage, '/tf', tf, qos_profile_sensor_data),
 n.create_subscription(TFMessage, '/tf_static', tf, QoSProfile(depth=10,durability=DurabilityPolicy.TRANSIENT_LOCAL)),
 n.create_subscription(Odometry, '/odom', odom, qos_profile_sensor_data),
]
cmd = n.create_publisher(Twist, '/cmd_vel', 10)
start = time.monotonic()
last_check = start
snapshot = {}
before_move = after_move = None
before_map = after_map = None
try:
    while time.monotonic() - start < args.seconds:
        elapsed = time.monotonic() - start
        if args.move:
            t = Twist()
            if 8 <= elapsed < 13:
                t.angular.z = .25
            elif 13 <= elapsed < 18:
                t.linear.x = .06
            if before_move is None and elapsed >= 7 and odoms:
                before_move = odoms[-1]
                before_map = hashes[-1] if hashes else None
            if elapsed >= 22 and odoms:
                after_move = odoms[-1]
                after_map = hashes[-1] if hashes else None
            cmd.publish(t)
        rclpy.spin_once(n, timeout_sec=.05)
        if time.monotonic() - last_check >= 1 and last_scan[0] is not None:
            last_check = time.monotonic()
            m = last_scan[0]
            try:
                buf.lookup_transform('map', m.header.frame_id, Time.from_msg(m.header.stamp))
                counts['tf_lookup_ok'] += 1
            except Exception as e:
                counts['tf_lookup_error'] += 1
                tf_errors.append(str(e))
        if elapsed > args.seconds - 2:
            snapshot = {t:[{'node':x.node_name,'gid':bytes(x.endpoint_gid).hex()} for x in n.get_publishers_info_by_topic(t)] for t in ['/point_cloud','/scan','/map','/clock','/tf','/tf_static']}
finally:
    if args.move:
        for _ in range(20):
            cmd.publish(Twist())
            rclpy.spin_once(n, timeout_sec=.05)
    nodes = n.get_node_names_and_namespaces()
    result = {
      'wall_seconds':round(time.monotonic()-start,2), 'counts':dict(counts),
      'cloud_width_min_max':[min(cloud_widths),max(cloud_widths)] if cloud_widths else None,
      'finite_range_min_max':[min(finite_values),max(finite_values)] if finite_values else None,
      'scan_time_span':scan_stamps[-1]-scan_stamps[0] if scan_stamps else 0,
      'scan_stamp_regressions':sum(b<a for a,b in zip(scan_stamps,scan_stamps[1:])),
      'map_dimensions_first_last':[map_dims[0],map_dims[-1]] if map_dims else [],
      'map_distinct_stamps':len(set(map_stamps)), 'map_distinct_contents':len(set(hashes)),
      'tf_parents':{k:sorted(v) for k,v in parents.items()},
      'tf_errors':tf_errors[-5:], 'publishers':snapshot,
      'node_counts':dict(collections.Counter(name for name,ns in nodes)),
      'movement_before_after':[before_move,after_move],
      'movement_map_changed': before_map != after_map if before_map and after_map else None,
    }
    with open(args.output,'w') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2),flush=True)
    n.destroy_node()
    rclpy.shutdown()
assert counts['scan'] > 10 and counts['scan_with_finite'] == counts['scan'], 'Invalid/empty scans observed'
assert counts['map_valid'] >= 2 and counts['map_valid'] == counts['map'], 'Invalid/no map'
assert counts['tf_lookup_ok'] > 2 and not tf_errors, 'TF lookup failed'
assert not counts['scan_negative_inf'] and not counts['scan_nan'] and not counts['scan_out_of_range']
assert result['scan_stamp_regressions'] == 0, 'Scan timestamps moved backwards'
for child, parent in [('odom','map'), ('base_link','odom'), ('lidar_link','base_link')]:
    assert parents[child] == {parent}, f'Conflicting or absent TF parent for {child}'
for topic in ['/point_cloud','/scan','/map','/clock']:
    assert len(snapshot[topic]) == 1, f'Duplicate/absent publisher: {topic}'
if args.move:
    assert result['movement_map_changed'], 'Map did not change after commanded movement'
print('PASS: complete chain acceptance.', flush=True)

