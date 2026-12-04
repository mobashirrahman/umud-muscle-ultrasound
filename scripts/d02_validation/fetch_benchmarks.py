"""Fetch original public expert benchmark archives with OSF-published hash verification."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
from urllib.request import Request,urlopen
import zipfile
root=Path('work/day2/external');root.mkdir(exist_ok=True)
entries=json.loads(Path('work/day1/osf_benchmarks.json').read_text())['data']
for entry in entries:
 name=entry['attributes']['name']
 if 'dynamic' not in name:continue
 p=root/name
 if not p.exists():
  urls=[entry['links']['download'],'https://files.de-1.osf.io/v1/resources/xbawc/providers/osfstorage/'+entry['id']+'?action=download']
  for url in urls:
   try:
    with urlopen(Request(url,headers={'User-Agent':'umud-research'}),timeout=60) as response:
     with p.open('wb') as f:
      while block:=response.read(1024*1024):f.write(block)
    break
   except Exception as e:print('DOWNLOAD_RETRY',name,type(e).__name__,flush=True)
 sha=hashlib.sha256(p.read_bytes()).hexdigest();assert sha==entry['attributes']['extra']['hashes']['sha256']
 target=root/p.stem;target.mkdir(exist_ok=True)
 with zipfile.ZipFile(p) as archive:
  for item in archive.infolist():
   assert not Path(item.filename).is_absolute() and '..' not in Path(item.filename).parts
  archive.extractall(target)
  names=archive.namelist()
 (target/'source_manifest.json').write_text(json.dumps(dict(source=entry['links']['download'],sha256=sha,bytes=p.stat().st_size,retrieved_utc=datetime.now(timezone.utc).isoformat(),license='Public UMUD expert benchmark: CC-BY-4.0 per organizer clarification3519719; archive notices retained'),indent=2))
 print('ARCHIVE',name,'files',len(names),'examples',names[:20],flush=True)
 for f in target.rglob('*'):
  if f.is_file() and f.suffix.lower() in {'.md','.txt','.csv','.xlsx','.xls'}:print('DOCUMENT',str(f),f.stat().st_size,flush=True)
