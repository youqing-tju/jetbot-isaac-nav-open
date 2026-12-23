import pathlib,os,signal,time
from office_nav.paths import REPO, DATA_ROOT
root=str(REPO)
selected=[];births={}
for proc in pathlib.Path('/proc').iterdir():
 if not proc.name.isdigit():continue
 try:
  args=(proc/'cmdline').read_bytes().decode(errors='replace').split('\0');cwd=str((proc/'cwd').resolve())
  if not args or not args[0]:continue
  owns_kit=pathlib.Path(args[0]).name=='kit' and any(a in [str(REPO/'office_nav/simulation/load_scene.py')] for a in args)
  owns_scan=args[0].startswith(str(DATA_ROOT/'ros_install')+os.sep) and 'pointcloud_to_laserscan_node' in args[0]
  owns_policy=cwd==root and any(a in ['office_nav.policies.ros_runner','office_nav.policies.guided_runner','office_nav.evaluation.evaluate_isaac'] for a in args[1:])
  owns_tf=False
  if pathlib.Path(args[0]).name=='static_transform_publisher':
   env=(proc/'environ').read_bytes().split(b'\0')
   owns_tf=f"ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID','43')}".encode() in env and '--child-frame-id' in args and 'lidar_link' in args and '0.30' in args
  if owns_kit or owns_scan or owns_policy or owns_tf:
   selected.append(int(proc.name));births[int(proc.name)]=(proc/"stat").read_text(encoding='utf-8').split(") ",1)[1].split()[19]
 except (OSError,ValueError):pass
for sig,delay in [(signal.SIGINT,3),(signal.SIGTERM,2),(signal.SIGKILL,0)]:
 for pid in selected:
  try:
   if pathlib.Path(f"/proc/{pid}/stat").read_text(encoding='utf-8').split(") ",1)[1].split()[19]==births[pid]:os.kill(pid,sig)
  except (ProcessLookupError,FileNotFoundError):pass
 if delay:time.sleep(delay)
print('Stopped deployment processes',selected)
