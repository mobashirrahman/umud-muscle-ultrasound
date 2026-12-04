"""Download the two original public Kaggle weight datasets for local GPU inference."""
from pathlib import Path
import json,zipfile
from kaggle.api.kaggle_api_extended import KaggleApi
a=KaggleApi();a.authenticate()
for ref in ['watehell/umud-r34-unet-weights','prvsiyan/umud-r34-5fold-unet-weights']:
 p=Path('work/day1/assets')/ref.replace('/','__')
 a.dataset_download_files(ref,path=str(p),quiet=True,unzip=False)
 for z in p.glob('*.zip'):
  with zipfile.ZipFile(z) as archive:archive.extractall(p/'weights')
 print('WEIGHTS_READY',ref,len(list((p/'weights').rglob('*.pt'))),flush=True)
