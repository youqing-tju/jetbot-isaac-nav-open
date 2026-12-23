"""Closed-loop representative tasks with physics ground truth used only for scoring/reset."""
import argparse,csv,datetime,json,math,os,time,signal
from pathlib import Path
from types import SimpleNamespace
import rclpy
from rclpy.signals import SignalHandlerOptions
from office_nav.policies.guided_runner import GuidedRunner as Runner
from office_nav.envs.base import fixed_tasks
from office_nav.evaluation.scoring import score_attempt
from office_nav.evaluation.tasks import load_tasks
from office_nav.simulation.video_control import read_status,write_command

from office_nav.paths import RUNTIME_DIR
ROOT=RUNTIME_DIR


def command(op,**kwargs):
    key=time.time_ns();tmp=ROOT/'command.tmp';tmp.write_text(json.dumps(dict(command_id=key,op=op,**kwargs)));os.replace(tmp,ROOT/'command.json');return key
def state():
    try:return json.loads((ROOT/'state.json').read_text(encoding='utf-8'))
    except (OSError,ValueError):return {}


def _utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _wait_video_ready(path,run_id,n,timeout=30.):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        rclpy.spin_once(n,timeout_sec=.02)
        status=read_status(path)
        if status.get('run_id')==run_id and status.get('ready'):
            return status
    raise RuntimeError('video recorder not ready: '+json.dumps(read_status(path)))


def _wait_video_done(path,run_id,n,timeout=45.):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        rclpy.spin_once(n,timeout_sec=.02)
        status=read_status(path)
        if status.get('run_id')==run_id and status.get('done'):
            if status.get('last_error'):
                raise RuntimeError('video encoding failed: '+json.dumps(status))
            return status
    raise RuntimeError('video encoder did not finish: '+json.dumps(read_status(path)))


def _wait_sim_seconds(n,seconds,timeout):
    start=state().get('sim_time')
    if start is None:raise RuntimeError('missing simulation time before video buffer')
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        rclpy.spin_once(n,timeout_sec=.02);n.stop()
        now=state().get('sim_time')
        if now is not None and now-start>=seconds:return now-start
    raise RuntimeError(f'simulation did not advance {seconds}s during video buffer')

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--tasks',default='T0-01,T1-01,T2-01');p.add_argument('--task-config');p.add_argument('--record',action='store_true');p.add_argument('--run-id');a=p.parse_args()
    run_id=a.run_id or a.out.name
    a.out.mkdir(parents=True,exist_ok=False)
    video_control=ROOT/'video_control.json';video_status=ROOT/'video_status.json'
    attempts=(a.out/'attempts.jsonl').open('a',encoding='utf-8')
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    def interrupt(sig,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGINT,interrupt);signal.signal(signal.SIGTERM,interrupt)
    n=Runner(SimpleNamespace(model=a.model,start_world=[0.,0.,0.],goal_world=[0.,0.],timeout=240.,trace=None));n.finished=True
    results=[]
    try:
        tasks=load_tasks(a.task_config)
        for task in [{t['id']:t for t in tasks}[name] for name in a.tasks.split(',')]:
            started_wall=time.monotonic();attempt=dict(event='start',run_id=run_id,task=task['id'],model=a.model,started_utc=_utc_now());attempts.write(json.dumps(attempt)+'\n');attempts.flush()
            n.stop();n.finished=True;reset_id=command('reset',task=task)
            deadline=time.monotonic()+60
            while True:
                n.stop();rclpy.spin_once(n,timeout_sec=.02);s=state()
                if s.get('id')==task['id'] and s.get('ready') and s.get('ack')==reset_id:break
                if time.monotonic()>deadline:raise RuntimeError('Isaac reset failed: '+str(s))
            if not all(math.isfinite(v) for v in s['pose']):raise RuntimeError('Non-finite reset pose')
            if math.dist(s['pose'][:2],[float(task['start_x']),float(task['start_y'])])>.10:raise RuntimeError('Reset position mismatch '+str(s['pose']))
            n.args.start_world=[*s['pose'][:2],math.degrees(s['pose'][2])]
            n.args.goal_world=[float(task['goal_x']),float(task['goal_y'])];n.args.timeout=int(task['max_steps'])*.1
            route_kind=task.get('route_kind') or ('full' if task['cart_mode']=='park_east' else 'local')
            n.set_route(route_kind)
            n.args.trace=str(a.out/(task['id']+'.policy.jsonl'));n.trace=open(n.args.trace,'w')
            n.align=None;n.pose=None;n.scan=None;n.initialized=False;n.last_tick=None;n.begin=None;n.minimum_stamp=n.now
            n.odom_wall=n.scan_wall=0.;n.odom_stamp=n.scan_stamp=0.;n.fault_since=None
            n.result_reason=None;n.result=None;n.invalid_inputs.clear()
            if a.record:
                write_command(video_control,'prepare',run_id,output_dir=str(a.out))
                _wait_video_ready(video_status,run_id,n)
                _wait_sim_seconds(n,1.0,20.)
            task_start_sim=state().get('sim_time')
            n.finished=False;command('start')
            wall_start=time.monotonic();start_sim=s['sim_time'];last_state=-1;reason='timeout';trajectory=[]
            truth_wall=time.monotonic()
            while not n.finished:
                rclpy.spin_once(n,timeout_sec=.02);s=state()
                if s.get('sim_time')!=last_state:
                    trajectory.append(dict(sim=s.get('sim_time'),pose=s.get('pose'),contacts=s.get('contacts',[]),
                                           cart_x=s.get('cart_x'),cart_state=s.get('cart_state')))
                    last_state=s.get('sim_time');truth_wall=time.monotonic()
                if s.get('pose') and not all(math.isfinite(v) for v in s['pose']):raise RuntimeError('Physics invalid during task')
                if s.get('contacts'):
                    reason='collision';n.stop();n.finished=True
                if time.monotonic()-wall_start>n.args.timeout*6+90:
                    reason='wall_timeout';n.stop();n.finished=True
                if time.monotonic()-wall_start>15 and time.monotonic()-n.clock_wall>5:
                    reason='sensor_lost';n.stop();n.finished=True
            n.stop();n.trace.close();n.trace=None
            if a.record:
                _wait_sim_seconds(n,1.0,20.)
                write_command(video_control,'stop',run_id)
                _wait_video_done(video_status,run_id,n)
            else:
                for _ in range(20):n.stop();rclpy.spin_once(n,timeout_sec=.02)
            truth_wall=time.monotonic()
            s=state();distance=math.dist(s['pose'][:2],n.args.goal_world)
            contact_reporting=s.get('contact_reporting',False) and not s.get('contact_parse_error')
            truth_age_s=max(time.monotonic()-truth_wall,abs(n.now-float(s.get('sim_time',n.now))))
            termination_reason=n.result_reason or reason
            scored=score_attempt(termination_reason=termination_reason,distance=distance,
                                 contacts=s.get('contacts',[]),unclassified=s.get('unclassified',[]),
                                 contact_reporting=contact_reporting,truth_age_s=truth_age_s)
            result=dict(task=task['id'],success=scored['success'],reason=scored['reason'],
                        termination_reason=termination_reason,world_end_error=distance,pose=s['pose'],
                        sim_seconds=s['sim_time']-start_sim,contacts=s.get('contacts'),
                        unclassified=s.get('unclassified'),contact_reporting=scored['contact_ok'],
                        world_start=n.args.start_world,model=a.model,
                        reached_0_2=scored['reached_0_2'],goal_tolerance_m=scored['goal_tolerance_m'],
                        truth_age_s=scored['truth_age_s'],truth_max_age_s=scored['truth_max_age_s'],
                        run_id=run_id,recorded=bool(a.record),task_start_sim=task_start_sim,
                        route_kind=route_kind,task_definition=task,
                        condition_freeze=task.get('condition_freeze'))
            (a.out/(task['id']+'.run.json')).write_text(json.dumps(result,indent=2))
            results.append(result);(a.out/(task['id']+'.groundtruth.json')).write_text(json.dumps(trajectory));(a.out/'results.json').write_text(json.dumps(results,indent=2));print(json.dumps(result),flush=True)
            attempts.write(json.dumps(dict(event='end',run_id=run_id,task=task['id'],ended_utc=_utc_now(),wall_seconds=time.monotonic()-started_wall,result=result))+'\n');attempts.flush()
    finally:
        n.stop()
        if n.trace:n.trace.close()
        attempts.close()
        n.destroy_node();rclpy.shutdown()
    if results and not all(r['success'] for r in results):raise SystemExit(2)
if __name__=='__main__':main()
