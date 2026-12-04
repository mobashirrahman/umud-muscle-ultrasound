"""Inspect original expert-annotated image archives for usable raw images and reference measurements."""
from datetime import datetime,timezone
from urllib.request import Request,urlopen
from pathlib import Path
import hashlib,json,zipfile
root=Path('work/day2/external')
for entry in json.loads(Path('work/day2/annotated_sources.json').read_text())['data']:
 name=entry['attributes']['name']
 if not name.endswith('.zip'):continue
 p=root/name
 if not p.exists():
  with urlopen(Request(entry['links']['download'],headers={'User-Agent':'umud-research'}),timeout=60) as r:
   with p.open('wb') as f:
    while block:=r.read(1024*1024):f.write(block)
 sha=hashlib.sha256(p.read_bytes()).hexdigest();assert sha==entry['attributes']['extra']['hashes']['sha256']
 target=root/p.stem;target.mkdir(exist_ok=True)
 with zipfile.ZipFile(p) as z:
  for item in z.infolist():assert not Path(item.filename).is_absolute() and '..' not in Path(item.filename).parts
  z.extractall(target);names=z.namelist()
 (target/'source_manifest.json').write_text(json.dumps(dict(url=entry['links']['download'],sha256=sha,bytes=p.stat().st_size,retrieved_utc=datetime.now(timezone.utc).isoformat(),license='OSF UMUD expert benchmark CC-BY-4.0 per organizer clarification3519719; original metadata retained'),indent=2))
 print(name,'files',len(names),'examples',names[:15],flush=True)
 print('extensions',dict(__import__('collections').Counter(Path(x).suffix.lower() for x in names)),flush=True)
