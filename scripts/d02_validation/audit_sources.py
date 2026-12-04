"""Screen reference inputs for exact, full-frame and cropped-image overlap before splitting."""
from pathlib import Path
from collections import Counter
from PIL import Image
import cv2,hashlib,io,json,zipfile
import numpy as np
cv2.setNumThreads(2)
def hashes(data):
 g=np.asarray(Image.open(io.BytesIO(data)).convert('L'))
 mask=(g>20).astype(np.uint8)
 mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((17,17),np.uint8))
 mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((11,11),np.uint8))
 n,_,stats,_=cv2.connectedComponentsWithStats(mask)
 crop=g
 if n>1:
  x,y,w,h,area=stats[1+np.argmax(stats[1:,4])]
  if area>.1*g.size and w>50 and h>50:crop=g[y:y+h,x:x+w]
 def dh(im):
  s=cv2.resize(im,(17,16),interpolation=cv2.INTER_AREA);return (s[:,1:]>s[:,:-1]).ravel()
 return hashlib.sha256(data).hexdigest(),dh(g),dh(crop)
rows=json.loads(Path('work/day2/annotation_inventory.json').read_text());records=[]
for r in rows:records.append(dict(image_id=r['cohort']+'_'+r['subject_id']+'_'+Path(r['raw']).stem,path=r['raw'],source='neuage',subject_id=r['cohort']+'_'+r['subject_id']))
for p in sorted(Path('work/day1/benchmark/extracted/benchmark_dataset_architecture_v0.1.0').glob('*.tif')):
 records.append(dict(image_id=p.stem,path=str(p),source='static35',subject_id=None))
ref=[hashes(Path(r['path']).read_bytes()) for r in records]
z=zipfile.ZipFile('work/day1/data/umud-challenge-muscle-architecture-in-ultrasound-data.zip')
for group,prefix in [('train',('apo_imgs_v1/','fasc_imgs_v1/')),('test',('test_images_v2/',))]:
 features=[hashes(z.read(n)) for n in z.namelist() if n.startswith(prefix) and n.lower().endswith(('.tif','.png','.tiff'))]
 byte_set={f[0] for f in features};full=np.array([f[1] for f in features]);roi=np.array([f[2] for f in features])
 for r,f in zip(records,ref):
  r[group+'_byte_match']=f[0] in byte_set
  r[group+'_full_distance']=int(np.count_nonzero(full!=f[1],axis=1).min())
  r[group+'_roi_distance']=int(min(np.count_nonzero(roi!=f[2],axis=1).min(),np.count_nonzero(full!=f[2],axis=1).min()))
  r[group+'_possible_overlap']=r[group+'_byte_match'] or min(r[group+'_full_distance'],r[group+'_roi_distance'])<=12
 print('SCREENED',group,len(features),flush=True)
# Group subjects together and merge any near-duplicate reference images across subjects/datasets.
parent=list(range(len(records)))
def find(i):
 while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
 return i
def union(i,j):parent[find(j)]=find(i)
subjects={}
for i,r in enumerate(records):
 s=r['subject_id']
 if s is not None:
  if s in subjects:union(i,subjects[s])
  subjects[s]=i
full=np.array([f[1] for f in ref]);roi=np.array([f[2] for f in ref])
for i in range(len(records)):
 near=(np.count_nonzero(full[i+1:]!=full[i],axis=1)<=12)|(np.count_nonzero(roi[i+1:]!=roi[i],axis=1)<=12)
 for j in np.flatnonzero(near)+i+1:union(i,int(j))
for i,r in enumerate(records):
 r['group_id']='g'+str(find(i));r['sha256']=ref[i][0]
for gid in sorted({r['group_id'] for r in records}):
 members=[r for r in records if r['group_id']==gid]
 for r in members:
  r['group_train_overlap']=any(m['train_possible_overlap'] for m in members)
  r['group_test_overlap']=any(m['test_possible_overlap'] for m in members)
Path('work/day2/source_overlap.json').write_text(json.dumps(records,indent=2))
summary={}
for source in ['neuage','static35']:
 rs=[r for r in records if r['source']==source]
 summary[source]=dict(images=len(rs),groups=len({r['group_id'] for r in rs}),train_possible_matches=sum(r['train_possible_overlap'] for r in rs),test_possible_matches=sum(r['test_possible_overlap'] for r in rs),no_detected_overlap_images=sum(not r['group_train_overlap'] and not r['group_test_overlap'] for r in rs))
summary['caveat']='No detected overlap is not proof of independence; full-frame and morphology-cropped dHash screening cannot exclude all shared acquisitions.'
Path('results/experiments/D02/source_overlap_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
