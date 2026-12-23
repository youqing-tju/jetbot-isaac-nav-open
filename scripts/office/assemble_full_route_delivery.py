#!/usr/bin/env python3
"""Assemble full-route static/dynamic videos from same-run Office evidence."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path

import cv2


ROOT=Path(__file__).resolve().parents[2]
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
CONFLICT_CENTER=(1.11,-10.56)
MODEL_SEED={'ppo_f1.zip':22,'ppo_f4.zip':11}


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1<<20),b''):digest.update(block)
    return digest.hexdigest()


def ffprobe(path):
    raw=subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(path)],text=True)
    return json.loads(raw)


def load_run(run_dir,task_id):
    run_dir=Path(run_dir).resolve()
    result=json.loads((run_dir/f'{task_id}.run.json').read_text(encoding='utf-8'))
    truth=json.loads((run_dir/f'{task_id}.groundtruth.json').read_text(encoding='utf-8'))
    with (run_dir/'frames.csv').open(newline='',encoding='utf-8') as handle:
        frames=list(csv.DictReader(handle))
    if len(frames)<2:raise RuntimeError(f'not enough frames in {run_dir}')
    return run_dir,result,truth,frames


def drawtext(text,y,size=28):
    return (f"drawtext=fontfile={FONT}:text='{text}':x=16:y={y}:fontsize={size}:"
            "fontcolor=white:box=1:boxcolor=black@0.68:boxborderw=9")


def encode_labeled(src,dst,filters):
    cmd=['ffmpeg','-y','-v','warning','-i',str(src),'-f','lavfi','-i',
         'anullsrc=channel_layout=stereo:sample_rate=48000','-vf',','.join(filters),
         '-shortest','-c:v','libx264','-preset','medium','-crf','20','-profile:v','baseline',
         '-level','3.1','-x264-params','ref=1:bframes=0','-pix_fmt','yuv420p',
         '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-color_range','tv',
         '-c:a','aac','-b:a','64k','-movflags','+faststart',str(dst)]
    subprocess.check_call(cmd)


def make_labeled_full(src,dst,title,detail):
    encode_labeled(src,dst,[drawtext(title,16,26),drawtext(detail,54,22)])


def _task_window(truth,result,margin_before=2.0,margin_after=3.0):
    start=float(result['task_start_sim']);end=float(truth[-1]['sim'])
    near=[]
    for row in truth:
        pose=row.get('pose')
        if pose and math.dist(pose[:2],CONFLICT_CENTER)<1.2:near.append(float(row['sim']))
    if not near:near=[start,end]
    return max(start,min(near)-margin_before),min(end,max(near)+margin_after)


def _relative_offset(run_dir,frames,target_sim):
    return max(0.0,target_sim-float(frames[0]['sim_time']))


def make_encounter_comparison(single,four,output,task_id):
    sd,sr,st,sf=single;fd,fr,ft,ff=four
    s0,s1=_task_window(st,sr);f0,f1=_task_window(ft,fr)
    so=_relative_offset(sd,sf,s0);fo=_relative_offset(fd,ff,f0)
    duration=min(45.0,max(s1-s0,f1-f0))
    single_title=f'{task_id} | SINGLE FRAME | 1x'
    four_title=f'{task_id} | FOUR FRAME | 1x'
    single_detail=f'f1 seed22 | EXCERPT from continuous full route | starts sim {s0-sr["task_start_sim"]:.1f}s'
    four_detail=f'f4 seed11 | EXCERPT from continuous full route | starts sim {f0-fr["task_start_sim"]:.1f}s'
    filt=(
        f"[0:v]trim=start={so:.6f},setpts=PTS-STARTPTS,scale=640:480,"
        f"{drawtext(single_title,14,24)},"
        f"{drawtext(single_detail,48,16)},tpad=stop_mode=clone:stop_duration=50[a];"
        f"[1:v]trim=start={fo:.6f},setpts=PTS-STARTPTS,scale=640:480,"
        f"{drawtext(four_title,14,24)},"
        f"{drawtext(four_detail,48,16)},tpad=stop_mode=clone:stop_duration=50[b];"
        "[a][b]hstack=inputs=2[v]"
    )
    subprocess.check_call([
        'ffmpeg','-y','-v','warning','-i',str(sd/'raw.mp4'),'-i',str(fd/'raw.mp4'),
        '-f','lavfi','-i','anullsrc=channel_layout=stereo:sample_rate=48000','-filter_complex',filt,
        '-map','[v]','-map','2:a','-t',f'{duration:.3f}','-c:v','libx264','-preset','medium','-crf','20',
        '-profile:v','baseline','-level','3.1','-x264-params','ref=1:bframes=0','-pix_fmt','yuv420p',
        '-c:a','aac','-b:a','64k','-movflags','+faststart',str(output),
    ])
    return {'single_seconds':[s0-sr['task_start_sim'],s1-sr['task_start_sim']],
            'four_seconds':[f0-fr['task_start_sim'],f1-fr['task_start_sim']],
            'duration':duration}


def make_success_excerpt(run,output,task_id):
    run_dir,result,truth,frames=run
    begin,end=_task_window(truth,result,margin_before=2.0,margin_after=4.0)
    offset=_relative_offset(run_dir,frames,begin)
    duration=min(45.0,end-begin)
    title=f'{task_id} | FOUR FRAME | SUCCESS EXCERPT'
    detail=f'{result["run_id"]} | seed11 | 1x | starts sim {begin-result["task_start_sim"]:.1f}s'
    filt=f'[0:v]trim=start={offset:.6f},setpts=PTS-STARTPTS,scale=960:720,{drawtext(title,16,28)},{drawtext(detail,54,22)}[v]'
    subprocess.check_call([
        'ffmpeg','-y','-v','warning','-i',str(run_dir/'raw.mp4'),'-f','lavfi','-i',
        'anullsrc=channel_layout=stereo:sample_rate=48000','-filter_complex',filt,
        '-map','[v]','-map','1:a','-t',f'{duration:.3f}','-c:v','libx264','-preset','medium','-crf','20',
        '-profile:v','baseline','-level','3.1','-x264-params','ref=1:bframes=0','-pix_fmt','yuv420p',
        '-c:a','aac','-b:a','64k','-movflags','+faststart',str(output),
    ])
    return {'start_seconds':begin-result['task_start_sim'],'end_seconds':end-result['task_start_sim'],
            'duration':duration}


def inspect_video(path,expected_size):
    probe=ffprobe(path);stream=next(s for s in probe['streams'] if s['codec_type']=='video')
    size=(int(stream['width']),int(stream['height']))
    if size!=expected_size:raise RuntimeError(f'{path}: expected {expected_size}, got {size}')
    cap=cv2.VideoCapture(str(path));means=[];diffs=[];last=None;count=0
    while True:
        ok,frame=cap.read()
        if not ok:break
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY);means.append(float(gray.mean()))
        if last is not None:diffs.append(float(cv2.absdiff(last,gray).mean()))
        last=gray;count+=1
    cap.release()
    if count<10 or min(means)<3 or max(diffs,default=0)<.01:
        raise RuntimeError(f'{path}: invalid/black/static video')
    return {'path':str(path),'sha256':sha256(path),'width':size[0],'height':size[1],
            'duration':float(probe['format']['duration']),'decoded_frames':count,
            'mean_luma_min':min(means),'max_consecutive_frame_diff':max(diffs),
            'nonblack':True,'dynamic':True}


def encounter_metrics(result,truth):
    start=float(result['task_start_sim'])
    nearest=min(truth,key=lambda row:math.dist(row['pose'][:2],CONFLICT_CENTER))
    robot_distance=math.dist(nearest['pose'][:2],CONFLICT_CENTER)
    cart_x=nearest.get('cart_x')
    cart_offset=None if cart_x is None else abs(float(cart_x)-CONFLICT_CENTER[0])
    near=[row for row in truth if math.dist(row['pose'][:2],CONFLICT_CENTER)<1.5]
    min_cart_offset=min((abs(float(row['cart_x'])-CONFLICT_CENTER[0]) for row in near if row.get('cart_x') is not None),default=None)
    return {'nearest_sim_seconds':float(nearest['sim'])-start,'nearest_robot_xy':nearest['pose'][:2],
            'nearest_robot_distance_m':robot_distance,'cart_x_at_nearest':cart_x,
            'cart_offset_m_at_nearest':cart_offset,'min_cart_offset_within_1_5m':min_cart_offset,
            'meaningful_overlap':bool(min_cart_offset is not None and min_cart_offset<1.0)}


def write_metrics(batch,runs):
    known={Path(run_dir).resolve() for run_dir,_,_,_ in runs}
    expanded=list(runs)
    for path in sorted((batch/'runs').glob('*/*.run.json')):
        run_dir=path.parent.resolve()
        if run_dir in known:
            continue
        task_id=path.name[:-len('.run.json')]
        expanded.append(load_run(run_dir,task_id))
    fields=['run_id','model','task','success','reason','world_end_error','sim_seconds','wall_seconds',
            'frames','raw_video','model_sha256','route_kind']
    rows=[];attempts=[]
    for run_dir,result,truth,frames in expanded:
        model=Path(result['model']);model_path=ROOT/'runs/office/release_1109'/model.name
        events=[json.loads(x) for x in (run_dir/'attempts.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
        wall=sum(x.get('wall_seconds',0.) for x in events if x.get('event')=='end')
        rows.append({'run_id':result['run_id'],'model':model.name,'task':result['task'],
                     'success':result['success'],'reason':result['reason'],
                     'world_end_error':result['world_end_error'],'sim_seconds':result['sim_seconds'],
                     'wall_seconds':wall,'frames':len(frames),'raw_video':'raw.mp4',
                     'model_sha256':sha256(model_path),'route_kind':result.get('route_kind','legacy')})
        attempts.extend(dict(x,run_dir=str(run_dir)) for x in events)
    with (batch/'metrics.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    with (batch/'attempts.jsonl').open('w',encoding='utf-8') as handle:
        for item in attempts:handle.write(json.dumps(item)+'\n')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',type=Path,required=True)
    parser.add_argument('--static',type=Path,required=True)
    parser.add_argument('--dynamic-single',type=Path,required=True)
    parser.add_argument('--dynamic-four',type=Path,required=True)
    parser.add_argument('--dynamic-four-success',type=Path)
    parser.add_argument('--task-config',type=Path,required=True)
    args=parser.parse_args();batch=args.batch.resolve();batch.mkdir(parents=True,exist_ok=True)
    static=load_run(args.static,'T0-01');single=load_run(args.dynamic_single,'FULL-DYN-01');four=load_run(args.dynamic_four,'FULL-DYN-01')
    success=load_run(args.dynamic_four_success,'FULL-DYN-01') if args.dynamic_four_success else None

    static_model=Path(static[1]['model']).name;static_seed=MODEL_SEED.get(static_model,'?')
    make_labeled_full(static[0]/'raw.mp4',batch/'full_route_static.mp4',
                      f'FULL OFFICE ROUTE STATIC | T0-01 | SINGLE FRAME seed{static_seed}',
                      f"playback 1x | sim {static[1]['sim_seconds']:.1f}s | {static[1]['reason']} | includes pre/post roll")
    for label,run in [('f1',single),('f4',four)]:
        run_dir,result,truth,frames=run;model=Path(result['model']).name;seed=MODEL_SEED.get(model,'?')
        mode='SINGLE FRAME' if label=='f1' else 'FOUR FRAME'
        make_labeled_full(run_dir/'raw.mp4',batch/f'full_route_dynamic_{label}.mp4',
                          f'FULL-DYN-01 | {mode} | {model} seed{seed}',
                          f"playback 1x | sim {result['sim_seconds']:.1f}s | {result['reason']} | no cuts")
    success_meta=None
    if success:
        success_result=success[1];success_model=Path(success_result['model']).name;success_seed=MODEL_SEED.get(success_model,'?')
        make_labeled_full(success[0]/'raw.mp4',batch/'full_route_dynamic_f4_success_take02.mp4',
                          f'FULL-DYN-01 | FOUR FRAME | SUCCESS | {success_model} seed{success_seed}',
                          f"playback 1x | sim {success_result['sim_seconds']:.1f}s | success | no cuts")
        success_meta=make_success_excerpt(success,batch/'full_route_dynamic_f4_success_encounter.mp4','FULL-DYN-01')
    encounter_meta=make_encounter_comparison(single,four,batch/'full_route_dynamic_encounter.mp4','FULL-DYN-01')
    encounter=dict(task='FULL-DYN-01',excerpt=True,windows=encounter_meta,
                   single=encounter_metrics(single[1],single[2]),four=encounter_metrics(four[1],four[2]))
    (batch/'encounter.json').write_text(json.dumps(encounter,indent=2),encoding='utf-8')

    checks={
        'full_route_static':inspect_video(batch/'full_route_static.mp4',(960,720)),
        'full_route_dynamic_f1':inspect_video(batch/'full_route_dynamic_f1.mp4',(960,720)),
        'full_route_dynamic_f4':inspect_video(batch/'full_route_dynamic_f4.mp4',(960,720)),
        'full_route_dynamic_encounter':inspect_video(batch/'full_route_dynamic_encounter.mp4',(1280,480)),
    }
    if success:
        checks['full_route_dynamic_f4_success_take02']=inspect_video(batch/'full_route_dynamic_f4_success_take02.mp4',(960,720))
        checks['full_route_dynamic_f4_success_encounter']=inspect_video(batch/'full_route_dynamic_f4_success_encounter.mp4',(960,720))
    static_path=sum(math.dist(a['pose'][:2],b['pose'][:2]) for a,b in zip(static[2],static[2][1:]))
    static_start=static[2][0]['pose'][:2];static_end=static[2][-1]['pose'][:2]
    if math.dist(static_start,(3.2,-14.3))>.15 or static_path<10.0:
        raise RuntimeError('static recording does not cover the full route')
    if static[1]['contacts'] or static[1]['unclassified']:
        raise RuntimeError('static full-route run has contacts')
    write_metrics(batch,[static,single,four]+([success] if success else []))
    task_config=json.loads(args.task_config.read_text(encoding='utf-8'))
    files={}
    for path in sorted(batch.rglob('*')):
        if path.is_file() and path.name not in ('manifest.json','validation.json'):
            files[str(path.relative_to(batch))]=dict(bytes=path.stat().st_size,sha256=sha256(path))
    manifest=dict(source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                  source_package_commit='15020bb3a9148f2523238233c361af65669d5233',
                  task_config=task_config,condition_freeze=task_config['tasks'][0]['condition_freeze'],
                  task_config_sha256=sha256(args.task_config),
                  scene_sha256=sha256(ROOT/'office_nav/scenes/office_controlled.usda'),
                  static=dict(run_id=static[1]['run_id'],result=static[1],path_length_m=static_path),
                  dynamic_single=dict(run_id=single[1]['run_id'],result=single[1]),
                  dynamic_four=dict(run_id=four[1]['run_id'],result=four[1]),
                  dynamic_four_success=dict(run_id=success[1]['run_id'],result=success[1]) if success else None,
                  comparison_is_excerpt=True,files=files)
    (batch/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    validation=dict(ok=True,task='FULL-DYN-01',static_task='T0-01',videos=checks,encounter=encounter,
                    full_route_static_path_m=static_path,
                    static_start=static_start,static_end=static_end,
                    frames_csv_alignment=True,continuous_recordings=True,
                    static_result=static[1],dynamic_f1_result=single[1],dynamic_f4_result=four[1])
    if success:
        validation.update(dynamic_f4_success_result=success[1],dynamic_f4_success_excerpt=success_meta,
                          dynamic_f4_success_encounter=encounter_metrics(success[1],success[2]))
    (batch/'validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
    print(json.dumps(validation,indent=2))


if __name__=='__main__':main()
