"""Inventory official public weights and save metadata before downloading."""
import json,time
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi
a=KaggleApi();a.authenticate()
root=Path('work/day1/assets');root.mkdir(exist_ok=True)
for ref in ['watehell/umud-r34-unet-weights','prvsiyan/umud-r34-5fold-unet-weights','auriclee/umud-n55-measurement-replay-assets']:
 d=root/ref.replace('/','__');d.mkdir(exist_ok=True)
 try:
  a.dataset_metadata(ref,str(d));r=a.dataset_list_files(ref,page_size=100).to_dict();(d/'files.json').write_text(json.dumps(r,indent=2));print(ref,json.dumps(r),flush=True)
 except Exception as e:print('ERROR',ref,type(e).__name__,str(e)[:500],flush=True)
 time.sleep(1)
