"""Build a private reproducible Kaggle script from reviewed local source modules."""
import hashlib,json
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi
root=Path(__file__).resolve().parent
api=KaggleApi();api.authenticate()
owner=api.get_config_value('username')
modules={p.name:p.read_text() for p in (root/'umud').glob('*.py')}
modules['seg.py']=modules['seg.py'].replace('torch.set_num_threads(4)','torch.set_num_threads(2)')
setup='''"""D01 automated UMUD image inference, five fixed candidates; private execution."""
import os,sys,subprocess
from pathlib import Path
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="2"
subprocess.run([sys.executable,"-m","pip","install","--disable-pip-version-check","-q",
                "segmentation-models-pytorch==0.5.0","rapidocr-onnxruntime==1.2.3"],check=True)
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",WANDB_MODE="disabled")
ROOT=Path("/kaggle/working")
(ROOT/"umud").mkdir(exist_ok=True)
'''
code=setup+'\nMODULES = '+repr(modules)+'\n'
code+='for name, body in MODULES.items():\n    (ROOT/"umud"/name).write_text(body)\n'
code+='sys.path.insert(0,str(ROOT))\n'
code+='(ROOT/"runner.py").write_text('+repr((root/'driver.py').read_text())+')\n'
code+='exec(compile((ROOT/"runner.py").read_text(),str(ROOT/"runner.py"),"exec"))\n'
folder=root/'kernel';folder.mkdir(exist_ok=True)
(folder/'run.py').write_text(code)
meta=dict(id=owner+'/umud-d01-five-automated-candidates',title='UMUD D01 Five Automated Candidates',code_file='run.py',
          language='python',kernel_type='script',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,
          dataset_sources=['watehell/umud-r34-unet-weights','prvsiyan/umud-r34-5fold-unet-weights'],
          competition_sources=['umud-challenge-muscle-architecture-in-ultrasound-data'],kernel_sources=[],
          machine_shape='NvidiaTeslaT4')
(folder/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
manifest=dict(script_sha256=hashlib.sha256(code.encode()).hexdigest(),
              modules={k:hashlib.sha256(v.encode()).hexdigest() for k,v in modules.items()},
              source_notebook='https://www.kaggle.com/code/prvsiyan/trying-some-stuff-with-ultrasound-geometry',
              sources=['https://www.kaggle.com/code/mawramusawwar/umud-two-u-nets-texture-angle-lb-0-30652',
                       'https://www.kaggle.com/code/watehell/ans-is-simple-physical-scale-u-net-geometry',
                       'https://www.kaggle.com/code/auriclee/0-29922-a-small-geometry-fix'],
              licenses={'code':'Apache-2.0 (Kaggle public notebook default; auriclee explicitly states Apache-2.0)',
                        'watehell_weights':'CC-BY-NC-SA-4.0','prvsiyan_weights':'CC-BY-NC-4.0',
                        'competition_data':'CC-BY-NC-SA-4.0'},
              training_overlap='Public weights trained on competition training images with group-aware folds as reported. '
                               'No independent scalar validation score is claimed; no manual test labels used.')
(folder/'build.json').write_text(json.dumps(manifest,indent=2))
print('built',folder,'bytes',len(code),'sha256',manifest['script_sha256'])
