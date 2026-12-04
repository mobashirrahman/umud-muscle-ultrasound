"""Check benchmark overlap before treating public expert data as validation."""
import hashlib,io,json,time,zipfile
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
cv2.setNumThreads(2)
root=Path('work/day1/benchmark/extracted/benchmark_dataset_architecture_v0.1.0')
def features(data):
 im=np.asarray(Image.open(io.BytesIO(data)).convert('L'));s=cv2.resize(im,(17,16),interpolation=cv2.INTER_AREA)
 return hashlib.sha256(data).hexdigest(),(s[:,1:]>s[:,:-1]).ravel()
bench=[features(p.read_bytes()) for p in sorted(root.glob('*.tif'))]
z=zipfile.ZipFile('work/day1/data/umud-challenge-muscle-architecture-in-ultrasound-data.zip')
result={}
for group,prefixes in [('train',('apo_imgs_v1/','fasc_imgs_v1/')),('test',('test_images_v2/',))]:
 vals=[features(z.read(n)) for n in z.namelist() if n.startswith(prefixes) and n.lower().endswith(('.tif','.png','.tiff'))]
 h=np.array([v[1] for v in vals]);nearest=np.array([np.min(np.count_nonzero(h!=b[1],axis=1)) for b in bench])
 result[group]=dict(images=len(vals),benchmark_byte_matches=len(set(b[0] for b in bench)&set(v[0] for v in vals)),
                     benchmark_near_matches={str(t):int((nearest<=t).sum()) for t in [0,6,12,20]},
                     minimum_hamming_distance=int(nearest.min()),median_hamming_distance=float(np.median(nearest)))
 print(group,result[group],flush=True)
result['caveat']='Perceptual matches are flags, not proof of identical acquisitions. Subject mapping is unavailable.'
Path('results/experiments/D01/benchmark_overlap.json').write_text(json.dumps(result,indent=2))
