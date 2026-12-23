import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from pxr import Usd,UsdGeom,Gf
from office_nav.paths import DEPLOY_SCENE
p=str(DEPLOY_SCENE);s=Usd.Stage.Open(p)
a=s.GetPrimAtPath('/World/jetbot/chassis').GetAttribute('xformOp:orient');a.Set(Gf.Quatf(1,0,0,0))
m=s.GetPrimAtPath('/World/jetbot/caster_material')
for name in ['physics:staticFriction','physics:dynamicFriction']:
 a=m.GetAttribute(name)
 if a:a.Set(.3)
s.GetPrimAtPath('/World/ros2_cmd_vel/differential_controller').GetAttribute('inputs:wheelRadius').Set(.0335)
c=UsdGeom.Cube.Define(s,'/World/moving_obstacle_1/ppo_lidar_panel');c.CreateSizeAttr(1.0);c.CreateDisplayColorAttr([Gf.Vec3f(.45,.55,.60)])
x=UsdGeom.Xformable(c);x.ClearXformOpOrder();x.AddTranslateOp().Set(Gf.Vec3d(0,0,.30));x.AddScaleOp().Set(Gf.Vec3f(.62,.42,.4))
s.GetRootLayer().Save();print('Applied existing odometry calibration and visible cart panel inside unchanged collision volume')
