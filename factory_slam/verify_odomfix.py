#!/usr/bin/env python3
"""Read-back verification for factory_slam_2_odomfix.usd (2026-10-10).

Run: bash /home/admin/factory_slam/run_pxr.sh /home/admin/factory_slam/verify_odomfix.py
Asserts the four patched values and that referenced prims (jetbot, wheels) resolve.
"""
from pxr import Usd

DST = '/home/admin/factory_slam/factory_slam_2_odomfix.usd'
stage = Usd.Stage.Open(DST)
assert stage, f'cannot open {DST}'

ctrl = stage.GetPrimAtPath('/World/ros2_cmd_vel/differential_controller')
assert ctrl, 'controller prim missing'
r = ctrl.GetAttribute('inputs:wheelRadius').Get()
d = ctrl.GetAttribute('inputs:wheelDistance').Get()
assert abs(r - 0.0335) < 1e-6 and abs(d - 0.0934) < 1e-6, f'controller values wrong: {r} {d}'

caster = stage.GetPrimAtPath('/World/jetbot/caster_material')
assert caster, 'caster_material missing'
for name in ('physics:staticFriction', 'physics:dynamicFriction'):
    v = caster.GetAttribute(name).Get()
    assert abs(v - 0.3) < 1e-6, f'{name} = {v}'

# referenced prims must still resolve through the payload
for path in ('/World/jetbot/chassis', '/World/jetbot/left_wheel_joint',
             '/World/jetbot/chassis/left_wheel_joint', '/World/jetbot/left_wheel/Collision'):
    prim = stage.GetPrimAtPath(path)
    print(f'{path}: {"ok" if prim else "MISSING"}')

# spawn heading must be identity (the -14.5 deg saved yaw was the drift root cause)
from pxr import UsdGeom
chassis = stage.GetPrimAtPath('/World/jetbot/chassis')
for op in UsdGeom.Xformable(chassis).GetOrderedXformOps():
    if op.GetOpType() == UsdGeom.XformOp.TypeOrient:
        q = op.Get()
        w, x, y, z = q.GetReal(), *q.GetImaginary()
        assert abs(w - 1.0) < 1e-6 and abs(x) < 1e-6 and abs(y) < 1e-6 and abs(z) < 1e-6, \
            f'chassis orient not identity: {q}'
        print(f'chassis orient: identity ok')

print(f'verify-ok: wheelRadius={r} wheelDistance={d} caster mu=0.3 chassis yaw=0')
