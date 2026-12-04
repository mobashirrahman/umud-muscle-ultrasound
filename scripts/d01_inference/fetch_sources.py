"""Fetch better-ranked public source notebooks and inventory their saved outputs."""
import json,time,hashlib
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi
api=KaggleApi();api.authenticate()
refs=['prvsiyan/trying-some-stuff-with-ultrasound-geometry','mobeenfatimah/muscle-architecture-5-fold-u-net-depth-fit','auriclee/0-29922-a-small-geometry-fix','mawramusawwar/umud-two-u-nets-texture-angle-lb-0-30652','watehell/ans-is-simple-physical-scale-u-net-geometry','ambrosm/umud-quick-and-dirty','paulritsche/umud-score']
root=Path('work/day1/sources');root.mkdir(exist_ok=True)
for ref in refs:
 d=root/ref.replace('/','__');d.mkdir(exist_ok=True)
 try:
  api.kernels_pull(ref,str(d),metadata=True)
  for p in d.glob('*.ipynb'):
   n=json.loads(p.read_text());code='\n\n'.join(''.join(c.get('source',[])) for c in n['cells'] if c['cell_type']=='code');(d/'source.py').write_text(code)
   print(ref,'code_chars',len(code),'sha256',hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
  files=api.kernels_list_files(ref,page_size=100).to_dict();(d/'output_files.json').write_text(json.dumps(files,indent=2));print('OUTPUTS',json.dumps(files)[:7000],flush=True)
 except Exception as e:print('ERROR',ref,type(e).__name__,str(e)[:300],flush=True)
 time.sleep(1)
