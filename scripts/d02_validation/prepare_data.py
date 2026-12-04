"""Freeze reference provenance, subject splits and the bounded PA search before modeling."""
from pathlib import Path
from collections import Counter
import hashlib,json,math
import pandas as pd
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'work/day2/data';OUT.mkdir(exist_ok=True)
inventory=json.loads((ROOT/'work/day2/annotation_inventory.json').read_text())
references=json.loads((ROOT/'work/day2/expert_line_references.json').read_text())
overlap=json.loads((ROOT/'work/day2/source_overlap.json').read_text())
by_path={str(Path(r['path']).resolve()):r for r in overlap}
ref_by_annotated={str(Path(r['annotated']).resolve()):r for r in references}
pair_quarantine={(r['cohort'],r['subject_id']) for r in inventory if r['registration_match']<.995}
qualified=[r for r in references if r['reference_status']=='supported']
for r in qualified:
 im=Image.open(ROOT/r['annotated']);assert abs(float(im.tag_v2[282])/float(im.tag_v2[283])-1)<1e-6
assert all(r['registration_match']>=.995 and r['overlay_recall']>=.95 for r in qualified)
subjects={}
for cohort in ['Young','Old']:
 ss=sorted({r['subject_id'] for r in qualified if r['cohort']==cohort},key=lambda s:hashlib.sha256(('D02-seed0|'+cohort+'|'+s).encode()).hexdigest())
 count=math.ceil(.25*len(ss))
 for i,s in enumerate(ss):subjects[(cohort,s)]='audit' if i<count else 'development'
images=[];pa_labels=[]
raw_rows=[]
for cohort in ['Young','Old']:
 for raw in sorted(next((ROOT/'work/day2/external').glob(cohort+'_ANON*0')).rglob('*.tiff')):
  matches=[r for r in inventory if str((ROOT/r['raw']).resolve())==str(raw.resolve()) and r['registration_match']>=.995]
  if matches:
   raw_rows.append(max(matches,key=lambda r:r['registration_match']))
  else:
   # Preserve every original raw input even when its annotation could not be registered.
   number=int(raw.stem.split('_')[-1]);ann=raw.with_name('ANON_'+str(number-1)+'.tif')
   r=next(r for r in inventory if str((ROOT/r['annotated']).resolve())==str(ann.resolve()))
   raw_rows.append(dict(r,raw=str(raw.resolve())))
for r in raw_rows:
 path=str((ROOT/r['raw']).resolve());q=ref_by_annotated[str((ROOT/r['annotated']).resolve())]
 o=by_path.get(path,dict(group_train_overlap=False,group_test_overlap=False,
                         sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest()))
 subject=r['cohort']+'_'+r['subject_id'];split=subjects.get((r['cohort'],r['subject_id']),'unlabelled')
 if o['group_train_overlap'] or o['group_test_overlap'] or (r['cohort'],r['subject_id']) in pair_quarantine:split='quarantine'
 image_id=r['cohort']+'_'+r['subject_id']+'_'+Path(r['raw']).stem
 images.append(dict(image_id=image_id,path=path,source='neuage',subject_id=subject,group_id=subject,split=split,
                    px_per_cm=r['px_per_cm'],sha256=o['sha256'],reference_status=q['reference_status']))
 if q['reference_status']=='supported':
  pa_labels.append(dict(image_id=image_id,pa_deg=q['pa_deg'],subject_id=subject,group_id=subject,cohort=r['cohort'],split=split,
                        reference_kind=q['pa_reference_kind'],overlay_recall=q['overlay_recall']))
static=ROOT/'work/day1/benchmark/extracted/benchmark_dataset_architecture_v0.1.0'
df=pd.read_excel(static/'Results_benchmark_architecture_v0.1.0.xlsx')
full=[]
for _,r in df.iterrows():
 stem=Path(str(r['ImageID'])).stem;p=next(static.glob(stem+'.*'));o=by_path[str(p.resolve())]
 y={target:float(np.nanmean([r[f'R{k}_{short}'] for k in range(1,8)])) for target,short in [('pa_deg','PA'),('fl_mm','FL'),('mt_mm','MT')]}
 assert np.isfinite(list(y.values())).all()
 full.append(dict(image_id=stem,**y,group_id=f'layout_{Image.open(p).size[0]}x{Image.open(p).size[1]}',
                  image_cluster=o['group_id'],possible_pretraining_overlap=o['group_train_overlap'],
                  reference_kind='expert_measured_available_rater_mean',
                  available_raters=int(sum(pd.notna(r[f'R{k}_PA']) for k in range(1,8)))))
 images.append(dict(image_id=stem,path=str(p.resolve()),source='static35',subject_id='',group_id=o['group_id'],split='transfer_audit',
                    px_per_cm=float(r['Scale_pixel_per_cm']),sha256=o['sha256'],reference_status='measured'))
old=ROOT/'work/day1/final_run';sc=pd.read_csv(old/'ruler_audit.csv').set_index('image_id')
for r in json.loads((old/'input_manifest.json').read_text()):
 v=sc.loc[r['alias']]
 images.append(dict(image_id=r['image_id'],path=r['path'],source='test',subject_id='',group_id='',split='prediction_only',
                    px_per_cm=float(v.sy)*10,px_per_cm_x=float(v.sx)*10,sha256=r['sha256'],reference_status='no_labels'))
# All external references use native square-pixel geometry with independently supplied physical scale.
for r in images:r.setdefault('px_per_cm_x',r['px_per_cm'])
assert len({r['image_id'] for r in images})==len(images)
pd.DataFrame(images).to_csv(OUT/'images.csv',index=False)
pd.DataFrame(pa_labels).to_csv(OUT/'pa_references.csv',index=False)
pd.DataFrame(full).to_csv(OUT/'measured_references35.csv',index=False)
grid=[dict(pa_at=at,tex_w=weight,q_high=q) for at in [.5,.65,.8,.9] for weight in [.25,.5,.75] for q in [.8,1.0]]
protocol=dict(seed=0,configs=grid,baseline=dict(pa_at=.9,tex_w=.5,q_high=.8),fixed_low_quantile=.2,
              changed_targets=['pa_deg'],fixed_targets=['fl_mm','mt_mm'],
              promotion=dict(heldout_subject_pa_normalized_delta=-.02,measured_transfer_umud_delta=-.005,
                             both_bootstrap95_upper_below_zero=True,minimum_transfer_layout_blocks=3),
              reference_kind='Expert-line-derived PA proxy; measured full UMUD is a separate one-time transfer audit',
              audit_policy='Freeze config before one-time audit; no retuning after audit; S1 remains default unless all gates pass')
(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.is_file()}
manifest['expert_decoder_sha256']=hashlib.sha256((ROOT/'work/day2/expert_lines.py').read_bytes()).hexdigest()
(OUT/'frozen_manifest.json').write_text(json.dumps(manifest,indent=2))
# Preselected blind QA examples, selected without prediction errors.
chosen=[]
for cohort in ['Young','Old']:
 rs=sorted([r for r in qualified if r['cohort']==cohort],key=lambda r:hashlib.sha256(r['annotated'].encode()).hexdigest())
 chosen.extend(rs[:4])
canvas=Image.new('RGB',(1200,4*330),'white');draw=ImageDraw.Draw(canvas)
for k,r in enumerate(chosen):
 im=Image.open(ROOT/r['annotated']).convert('RGB');d=ImageDraw.Draw(im)
 for poly in [r['upper'],r['deep']]:
  pts=[(x,float(np.polyval(poly,x))) for x in range(im.width)];d.line(pts,fill=(30,180,255),width=1)
 for f in r['fascicles']:d.line([tuple(p) for p in f['vertices']],fill=(0,255,170),width=1)
 im.thumbnail((600,304));x=(k%2)*600;y=(k//2)*330;canvas.paste(im,(x,y+25));draw.text((x+4,y+4),r['cohort']+' | decoder recall '+str(round(r['overlay_recall'],3)),fill='black')
canvas.save(ROOT/'work/day2/reference_qa.png')
summary=dict(images=len(images),qualified_views=len(pa_labels),qualified_subjects=len(set(r['subject_id'] for r in pa_labels)),
             splits={s:dict(views=sum(r['split']==s for r in pa_labels),subjects=len({r['subject_id'] for r in pa_labels if r['split']==s})) for s in ['development','audit','quarantine']},
             transfer_measured=35,transfer_no_detected_overlap=sum(not r['possible_pretraining_overlap'] for r in full),
             transfer_layout_blocks=len({r['group_id'] for r in full if not r['possible_pretraining_overlap']}),
             unsupported_reference_views=len(inventory)-len(pa_labels),all_raw_inputs_preserved=True,
             pair_quarantined_subjects=len(pair_quarantine),
             overlap_screened_unique_raw_inputs=len({r['path'] for r in overlap if r['source']=='neuage'}))
(ROOT/'results/experiments/D02/data_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
