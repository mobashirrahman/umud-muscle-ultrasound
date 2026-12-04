"""Independently decode the visible vertical rulers using the public AmbrosM implementation."""
import ast,json
from pathlib import Path
from glob import glob
import numpy as np
import pandas as pd
from PIL import Image
source=Path('work/day1/sources/ambrosm__umud-quick-and-dirty/source.py').read_text()
# The public notebook includes IPython magics later; parse only the inspected ruler function.
start=source.index('def collect_metadata(');end=source.index('\n\ntest_df = collect_metadata',start)
ns={'np':np,'pd':pd,'Image':Image,'glob':glob,
    'competition_dir':str(Path('work/day1/data/extracted').resolve())}
exec(compile(source[start:end],'<reviewed AmbrosM ruler decoder>','exec'),ns)
df=ns['collect_metadata']('test_images_v2/test_set_v2/IMG_*.*')
assert len(df)==309 and df.image_id.is_unique
assert df.px_per_cm.between(30,400).all()
df.to_csv('results/experiments/D01/independent_vertical_rulers.csv',index=False)
summary=df.groupby(['height','width','filetype']).px_per_cm.agg(['size','min','median','max']).reset_index()
Path('results/experiments/D01/ruler_summary.json').write_text(summary.to_json(orient='records',indent=2))
print('all309_visible_rulers_decoded',True)
print(summary.to_string(index=False))
