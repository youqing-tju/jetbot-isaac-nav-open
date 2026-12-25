"""Run all fixed conditions with a reference driver and record measured results."""
import csv
import json
import math
from datetime import datetime
from pathlib import Path
from .check_office_cart import OfficeCartEnv, DT
from .check_t0 import REPO

ROOT = Path(__file__).resolve().parent


class TaskEnv(OfficeCartEnv):
    def __init__(self, task):
        self.task = task
        start = (float(task['start_x']), float(task['start_y']), math.radians(float(task['yaw_deg'])))
        super().__init__(phase=float(task['phase']), start=start)
        self.max_steps = int(task['max_steps'])

    def _fixed(self):
        return self.base_map, [], self.start, (float(self.task['goal_x']), float(self.task['goal_y']))

    def cart_state(self):
        if self.task['cart_mode'] == 'park_east':
            return 'park', self.cart['start_x']
        return super().cart_state()

def run(task, route, folder):
    env = TaskEnv(task)
    try:
        _, info = env.reset(seed=int(task['seed']))
        route_kind = task.get('route_kind') or ('full' if task['cart_mode'] == 'park_east' else 'local')
        targets = route[1:] if route_kind == 'full' else [info['goal_map']]
        index = 0
        wait_steps = 0
        trace = folder / (task['id'] + '.csv')
        with trace.open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['step','x','y','yaw_rad','cart_state','cart_x','command_v','command_w'])
            while True:
                x,y,yaw = info['pose_map']
                if index < len(targets)-1 and math.dist((x,y),targets[index]) < .025:
                    index += 1
                gx,gy = targets[index]
                error = math.atan2(gy-y,gx-x)-yaw
                error = math.atan2(math.sin(error),math.cos(error))
                v = .12 if abs(error)<.08 else 0.
                w = max(-.8,min(.8,2*error))
                state,cx = env.cart_state()
                if state!='park' and cx is not None and y<env.cart['lane_y'] and abs(cx-env.cart['block_x'])<env.cart['size_xyz'][0]/2+.22:
                    wait_steps += 1
                    v,w = 0.,0.
                _,_,done,timeout,info = env.step((v,w))
                writer.writerow([info['steps'],*info['pose_map'],*env.cart_state(),v,w])
                if done or timeout:
                    return [task['id'],info['success'],info['collision'],timeout,
                            round(info['steps']*DT,2),round(wait_steps*DT,2),trace.name]
    finally:
        env.close()


if __name__ == '__main__':
    folder = ROOT / ('reference_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir()
    route = json.loads((REPO/'scenes/c_office_config.json').read_text())['route']
    with (ROOT/'tasks.csv').open() as f, (folder/'summary.csv').open('w',newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['task','success','collision','timeout','sim_seconds','wait_seconds','trace'])
        passed = 0
        for task in csv.DictReader(f):
            row = run(task,route,folder)
            writer.writerow(row)
            out.flush()
            passed += int(row[1])
            print(row[0], 'arrived',row[1], 'collision',row[2], 'wait_seconds',row[5], flush=True)
        print(f'Reference script reached {passed}/15; results directory {folder}')
