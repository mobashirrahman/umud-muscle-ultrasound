"""Audit training duplication and image overlap without reading scalar test answers."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json,zipfile,time
z=zipfile.ZipFile('work/day1/data/umud-challenge-muscle-architecture-in-ultrasound-data.zip')
start=time.time();maps={}
for kind,prefix in [('apo','apo_imgs_v1/'),('fasc','fasc_imgs_v1/'),('test','test_images_v2/')]:
 ns=[n for n in z.namelist() if n.startswith(prefix) and n.lower().endswith(('.tif','.png','.tiff'))]
 maps[kind]={Path(n).stem:hashlib.sha256(z.read(n)).hexdigest() for n in ns}
 print('hashed',kind,len(ns),flush=True)
maskns=[n for n in z.namelist() if n.startswith('fasc_masks_v1/') and n.lower().endswith(('.tif','.png','.tiff'))]
masks={Path(n).stem:hashlib.sha256(z.read(n)).hexdigest() for n in maskns}
groups=Counter((sha,masks[s]) for s,sha in maps['fasc'].items())
common=set(maps['fasc'])&set(maps['apo'])
result={'counts':{k:len(v) for k,v in maps.items()},'unique_fasc_image_mask_pairs':len(groups),
        'duplicate_group_count':sum(v>1 for v in groups.values()),'duplicate_records':sum(v-1 for v in groups.values()),
        'fasc_apo_common_stems':len(common),'common_stems_identical_images':sum(maps['fasc'][s]==maps['apo'][s] for s in common),
        'train_test_byte_overlap':{k:len(set(maps[k].values())&set(maps['test'].values())) for k in ['apo','fasc']},
        'note':'Byte hashes alone cannot exclude perceptual near-duplicates. No scalar validation labels available.',
        'seconds':time.time()-start}
Path('results/experiments/D01/bundle_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
