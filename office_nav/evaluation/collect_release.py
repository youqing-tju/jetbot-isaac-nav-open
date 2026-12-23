from pathlib import Path
import json,hashlib,csv,zipfile
from office_nav.paths import DATA_ROOT
root=DATA_ROOT;out=root/'release_1109'
runs=[]
for d in sorted((root/'runs').glob('release_transfer*')):
 c=json.loads((d/'config.json').read_text(encoding='utf-8'));done=json.loads((d/'completion.json').read_text(encoding='utf-8'));r=json.loads((d/'heldout/results.json').read_text(encoding='utf-8'))
 runs.append(dict(run=d.name,frames=c['frames'],seed=c['seed'],steps=done['actual_steps'],success=sum(x['success'] for x in r),total=len(r),results=r,config=c))
real=[]
for f in [1,4]:
 real.extend([dict(frames=f,**r) for r in json.loads((root/f'isaac_results/f{f}_map_aligned/results.json').read_text(encoding='utf-8'))])
 assert all(r['success'] and not r['contacts'] and not r['unclassified'] and r['contact_reporting'] for r in real if r['frames']==f)
fresh={str(f):json.loads((out/f'fresh93001_f{f}.json').read_text(encoding='utf-8')) for f in [1,4]}
models={str(f):dict(file=f'ppo_f{f}.zip',sha256=hashlib.sha256((out/f'ppo_f{f}.zip').read_bytes()).hexdigest()) for f in [1,4]}
summary=dict(date='2026-11-09',method='fixed global route + static-map-assisted lidar PPO local control',runs=runs,isaac=real,fresh=fresh,models=models,selection=json.loads((out/'selection.json').read_text(encoding='utf-8')),contracts=(root/'logs/release_contract.txt').read_text(encoding='utf-8')+(root/'logs/guided_ros_contract.txt').read_text(encoding='utf-8'))
(out/'final_summary.json').write_text(json.dumps(summary,indent=2))
with (out/'isaac_summary.csv').open('w') as f:
 keys=['frames','task','success','reason','world_end_error','sim_seconds','contact_reporting'];w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(real)
with (out/'regression_summary.csv').open('w') as f:
 keys=['frames','seed','task','success','collision','timeout','sim_seconds','end_error','travelled'];w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader()
 for run in runs:
  for row in run['results']:w.writerow(dict(frames=run['frames'],seed=run['seed'],**row))
print('FINAL_SUMMARY',[(r['frames'],r['seed'],r['success']) for r in runs], 'Isaac',len(real))
