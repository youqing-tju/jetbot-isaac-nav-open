import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from pxr import Usd,Sdf,UsdGeom,UsdPhysics,Gf
from pathlib import Path
import os
from office_nav.paths import REPO, DEPLOY_SCENE
source=str(REPO/'scenes'/'c_office_lite.usd')
out=DEPLOY_SCENE
out.parent.mkdir(parents=True,exist_ok=True)
base=Sdf.Layer.FindOrOpen(source)
l=Sdf.Layer.CreateNew(str(out));l.subLayerPaths=[os.path.relpath(source,out.parent).replace('\\','/')]
for key in ['metersPerUnit','upAxis','kilogramsPerUnit','timeCodesPerSecond','framesPerSecond','defaultPrim']:
 if base.pseudoRoot.HasInfo(key):l.pseudoRoot.SetInfo(key,base.pseudoRoot.GetInfo(key))
l.pseudoRoot.SetInfo('metersPerUnit',1.0);l.pseudoRoot.SetInfo('upAxis','Z')
l.startTimeCode=0;l.endTimeCode=100000;l.Save()
s=Usd.Stage.Open(l)
assert UsdGeom.GetStageMetersPerUnit(s)==1 and UsdGeom.GetStageUpAxis(s)=='Z'
s.GetPrimAtPath('/Graphs/differential_controller/ArticulationController').GetAttribute('inputs:execIn').SetConnections([])
node=s.GetPrimAtPath('/World/ros2_cmd_vel/differential_controller')
for name,value in [('wheelDistance',.0934),('wheelRadius',.0337),('maxLinearSpeed',.15),('maxAngularSpeed',.8),('maxWheelSpeed',8.)]:node.GetAttribute('inputs:'+name).Set(value)
node.GetAttribute('inputs:execIn').SetConnections(['/World/ros2_cmd_vel/cmd_vel.outputs:execOut'])
s.GetPrimAtPath('/World/ros2_cmd_vel/articulation_controller').GetAttribute('inputs:execIn').SetConnections(['/World/ros2_cmd_vel/cmd_vel.outputs:execOut'])
for p in Usd.PrimRange(s.GetPrimAtPath('/World/jetbot')):
 for name in ['physics:velocity','physics:angularVelocity']:
  a=p.GetAttribute(name)
  if a:a.Set(Gf.Vec3f(0))
for op in UsdGeom.Xformable(s.GetPrimAtPath('/World/jetbot/chassis/lidar')).GetOrderedXformOps():
 if op.GetOpType()==UsdGeom.XformOp.TypeTranslate:op.Set(Gf.Vec3d(0,0,.30))
l.Save();print(out)
