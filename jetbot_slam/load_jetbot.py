"""Run by Isaac Sim --exec; open the saved scene and begin simulation."""
import asyncio
import omni.kit.app
import omni.usd
import omni.timeline

async def load():
    app = omni.kit.app.get_app()
    for _ in range(30):
        await app.next_update_async()
    ok, error = await omni.usd.get_context().open_stage_async('/home/admin/Downloads/jetbot_ros2_base.usd')
    if not ok:
        raise RuntimeError(f'JetBot stage failed to load: {error}')
    for _ in range(60):
        await app.next_update_async()
    omni.timeline.get_timeline_interface().play()
    print('JETBOT_READY: saved scene loaded and simulation playing', flush=True)

    # Record a geometry cross-check without creating another render product.
    import json
    import numpy as np
    import omni.replicator.core as rep
    from pxr import UsdGeom, Gf
    for _ in range(90):
        await app.next_update_async()
    stage = omni.usd.get_context().get_stage()
    sensor = stage.GetPrimAtPath('/World/jetbot/chassis/lidar/RPLIDAR_S2E')
    products = [p for p in stage.Traverse() if p.GetTypeName() == 'RenderProduct' and p.GetRelationship('camera').GetTargets() == [sensor.GetPath()]]
    if products:
        annotator = rep.AnnotatorRegistry.get_annotator('RtxSensorCpuIsaacCreateRTXLidarScanBuffer')
        annotator.attach([str(products[0].GetPath())])
        result = None
        for _ in range(120):
            await app.next_update_async()
            points = annotator.get_data().get('data', np.empty((0, 3)))
            obstacle_points = [p for p in points if np.linalg.norm(p) > .3]
            if len(obstacle_points) >= 10:
                matrix = UsdGeom.Xformable(sensor).ComputeLocalToWorldTransform(0)
                cube = stage.GetPrimAtPath('/World/Cube')
                bounds = UsdGeom.BBoxCache(0, ['default', 'render']).ComputeWorldBound(cube).ComputeAlignedBox()
                lo, hi = np.array(bounds.GetMin()), np.array(bounds.GetMax())
                errors = []
                for point in obstacle_points:
                    world = np.array(matrix.Transform(Gf.Vec3d(*map(float, point))))
                    outside = np.maximum(np.maximum(lo-world,world-hi),0)
                    error = np.linalg.norm(outside) if np.any(outside) else np.min(np.minimum(world-lo,hi-world))
                    errors.append(float(error))
                result = {'points_checked':len(errors),'cube_bounds':[lo.tolist(),hi.tolist()],
                          'median_surface_error_m':float(np.median(errors)),
                          'p95_surface_error_m':float(np.percentile(errors,95))}
                break
        if result is not None:
            with open('/home/admin/jetbot_slam/logs/geometry_check.json','w') as f:
                json.dump(result,f,indent=2)
            print('JETBOT_GEOMETRY_CHECK:', result, flush=True)
        annotator.detach([str(products[0].GetPath())])

_jetbot_load_task = asyncio.ensure_future(load())
