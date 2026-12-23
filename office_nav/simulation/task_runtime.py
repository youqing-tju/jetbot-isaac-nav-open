"""Isaac-only deterministic episode reset, ground-truth scoring and contact records."""
import json,math,os
from pathlib import Path
from office_nav.paths import RUNTIME_DIR
ROOT=RUNTIME_DIR
ROOT.mkdir(parents=True,exist_ok=True)
state={'id':None,'ready':False,'started':False,'contacts':[],'unclassified':[]}
ns=None;dc=None;sub=None;physics_sub=None;last_command=None;frame=0;simulation_time=0.

def physics_step(dt):
    global simulation_time
    simulation_time+=float(dt)

def configure(namespace):
    global ns,sub,physics_sub
    ns=namespace
    from pxr import UsdPhysics,PhysxSchema,Usd,UsdGeom
    stage=ns['omni'].usd.get_context().get_stage()
    assert UsdGeom.GetStageMetersPerUnit(stage)==1.0 and UsdGeom.GetStageUpAxis(stage)=='Z', 'Invalid scene metrics'
    state.update(stage_units=1.0,stage_up_axis='Z',scene=ns['SCENE'])
    for p in Usd.PrimRange(stage.GetPrimAtPath('/World/jetbot')):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr().Set(0.)
    try:
        import omni.physx
        physics_sub=omni.physx.get_physx_interface().subscribe_physics_step_events(physics_step)
        sub=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
        state['contact_reporting']=True
    except Exception as e:state['contact_reporting']=False;state['contact_error']=str(e)

def on_contact(headers,data):
    if not state['started']:return
    from pxr import PhysicsSchemaTools
    for h in headers:
        try:
            a=str(PhysicsSchemaTools.intToSdfPath(h.actor0));b=str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            if a.startswith('/World/jetbot')==b.startswith('/World/jetbot'):continue
            other=b if a.startswith('/World/jetbot') else a
            if any(t in other.lower() for t in ['ground','floor','plane']):continue
            key='contacts' if any(t in other.lower() for t in ['furniture','wall','obstacle','box_gap','bin_gap']) else 'unclassified'
            if other not in state[key]:state[key].append(other)
        except Exception as e:state['contact_parse_error']=str(e)

def handles():
    global dc
    from omni.isaac.dynamic_control import _dynamic_control
    if dc is None:dc=_dynamic_control.acquire_dynamic_control_interface()
    art=dc.get_articulation('/World/jetbot')
    if art==_dynamic_control.INVALID_HANDLE:return None,None
    return art,dc.get_articulation_root_body(art)

def update(namespace):
    global ns,last_command,frame
    ns=namespace;frame+=1
    if frame%3:return
    if not ns['omni'].timeline.get_timeline_interface().is_playing():return
    try:
        art,body=handles()
        if art is None:return
        now=simulation_time
        command=ROOT/'command.json'
        if command.exists():
            obj=json.loads(command.read_text(encoding='utf-8'));key=obj.get('command_id')
            if key!=last_command:
                last_command=key;state['ack']=key;op=obj['op']
                if op=='quit':ns['omni'].kit.app.get_app().post_quit();return
                if op=='reset':
                    from omni.isaac.dynamic_control import _dynamic_control
                    t=obj['task'];yaw=math.radians(float(t['yaw_deg']))
                    pose=_dynamic_control.Transform();pose.p=(float(t['start_x']),float(t['start_y']),.04);pose.r=(0.,0.,math.sin(yaw/2),math.cos(yaw/2))
                    dc.set_rigid_body_pose(body,pose)
                    for i in range(dc.get_articulation_body_count(art)):
                        b=dc.get_articulation_body(art,i);dc.set_rigid_body_linear_velocity(b,(0.,0.,0.));dc.set_rigid_body_angular_velocity(b,(0.,0.,0.))
                    dc.set_articulation_dof_velocity_targets(art,[0.]*dc.get_articulation_dof_count(art));dc.wake_up_articulation(art)
                    ns['MODE']='static' if t['cart_mode']=='park_east' else 'moving'
                    ns['_state']['phase']=float(t['phase']);ns['_state']['paused']=True
                    ns['_apply_phase']();ns['_apply_obstacle']()
                    state.update(id=t['id'],task=t,ready=False,started=False,settle_until=now+.6,contacts=[],unclassified=[])
                elif op=='start':
                    ns['_state']['phase']=float(state['task']['phase']);ns['_state']['sim_time']=now
                    ns['_apply_phase']();ns['_apply_obstacle']();ns['_state']['paused']=False
                    state.update(started=True,start_sim=now,contacts=[],unclassified=[])
        p=dc.get_rigid_body_pose(body);q=p.r
        yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        state.update(sim_time=now,pose=[p.p.x,p.p.y,yaw],height=p.p.z,cart_x=ns['_state']['x'],cart_state=ns['_state']['state'])
        if not state['ready'] and state.get('settle_until',float('inf'))<=now:state['ready']=True
        tmp=ROOT/'state.tmp';tmp.write_text(json.dumps(state));os.replace(tmp,ROOT/'state.json')
    except Exception as e:
        (ROOT/'error.txt').write_text(repr(e))
