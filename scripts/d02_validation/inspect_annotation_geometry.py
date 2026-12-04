"""Audit raw/annotated registration and red-line structure without evaluating any model."""
from pathlib import Path
from collections import Counter
import re,json
import cv2,numpy as np
from PIL import Image
cv2.setNumThreads(2)
rows=[]
for cohort in ['Young','Old']:
 root=next(Path('work/day2/external').glob(cohort+'_ANON*0'))
 for ann in sorted(root.rglob('*.tif')):
  a=np.asarray(Image.open(ann).convert('RGB')).astype(np.int16);raws=list(ann.parent.glob('*.tiff'));best=None
  for raw in raws:
   r=np.asarray(Image.open(raw).convert('RGB')).astype(np.int16)
   if a.shape[0]!=r.shape[0] or a.shape[1]<r.shape[1]:continue
   dx=(a.shape[1]-r.shape[1])//2;c=a[:,dx:dx+r.shape[1]]
   colored=(c.max(2)-c.min(2))>20;valid=~colored
   difference=np.abs(c-r).max(2);match=float((difference[valid]<=2).mean())
   if best is None or match>best[0]:best=(match,raw,r,dx)
  if best is None:continue
  match,raw,r,dx=best;canvas=np.zeros_like(a);canvas[:,dx:dx+r.shape[1]]=r
  red=(a[:,:,0]>150)&(a[:,:,0]-a[:,:,1]>50)&(a[:,:,0]-a[:,:,2]>50)&(np.abs(a-canvas).max(2)>10)
  run_counts=[]
  for x in range(a.shape[1]):
   ys=np.flatnonzero(red[:,x]);runs=np.split(ys,np.flatnonzero(np.diff(ys)>1)+1) if len(ys) else []
   run_counts.append(len(runs))
  row=dict(cohort=cohort,subject_id=ann.parent.parent.name,annotated=str(ann),raw=str(raw),registration_match=match,dx=dx,
           annotated_width=a.shape[1],height=a.shape[0],red_pixels=int(red.sum()),
           columns_five_runs=int((np.array(run_counts)==5).sum()),max_runs=max(run_counts),
           px_per_cm=float(Image.open(ann).tag_v2.get(282,0)))
  rows.append(row)
Path('work/day2/annotation_inventory.json').write_text(json.dumps(rows,indent=2))
print('images',len(rows),'subjects',len({(r['cohort'],r['subject_id']) for r in rows}),'min_registration',min(r['registration_match'] for r in rows),
      'registration_failures',sum(r['registration_match']<.995 for r in rows),'five_run_columns_ge30',sum(r['columns_five_runs']>=30 for r in rows),
      'max_run_counts',Counter(r['max_runs'] for r in rows),'pixel_per_cm_range',[min(r['px_per_cm'] for r in rows),max(r['px_per_cm'] for r in rows)])
