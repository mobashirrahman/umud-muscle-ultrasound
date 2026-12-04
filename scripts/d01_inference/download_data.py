"""Download the authorized competition bundle and official public model assets."""
import json,time
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi
a=KaggleApi();a.authenticate()
root=Path('work/day1/data');root.mkdir(exist_ok=True)
try:
 a.competition_download_files('umud-challenge-muscle-architecture-in-ultrasound-data',path=str(root),quiet=True)
 print('competition_download_complete',[(p.name,p.stat().st_size) for p in root.iterdir()],flush=True)
except Exception as e:print('competition_download_error',type(e).__name__,str(e)[:500],flush=True)
