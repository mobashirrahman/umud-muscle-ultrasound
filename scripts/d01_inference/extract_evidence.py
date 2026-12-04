"""Create source-linked atomic claims from complete archived UMUD discussions."""
import json
from pathlib import Path
root=Path('results/experiments/D01')
records={r['record_id']:r for r in map(json.loads,Path('research/kaggle_discussions/20261112T173938Z/messages.jsonl').read_text().splitlines())}
claims=[
 ('C01','Use vertical scale; square pixels assumed, horizontal ticks1cm only when vertical absent.', ['comment:3438006','comment:3537207','comment:3550519'],'data','Use controlled square-pixel variant; do not confuse DPI with acoustic scale.'),
 ('C02','MT is vertical column distance, at three locations using inner borders.', ['comment:3547100','comment:3548494','comment:3445443'],'data','Use vertical thickness and remove apo band thickness.'),
 ('C03','PA is relative to deep aponeurosis; two raters each analyzed three samples, averaged.', ['comment:3547100','comment:3548494','comment:3545625'],'data','Estimate relative angle; do not treat PA and FL as exactly linked targets.'),
 ('C04','FL fascicles chosen to minimize extrapolation; only superficial muscle is target.', ['comment:3531606','comment:3444976'],'data','Choose upper two plausible apo bands; audit long extrapolations.'),
 ('C05','Sample submission values are plausible placeholders, not measured calibration labels.', ['comment:3529082'],'validation','Never tune scale or outputs to the two template examples.'),
 ('C06','Fascicle training has670 duplicate pairs; organizer recommends removing duplicates before splits.', ['topic:740356','comment:3522654'],'validation','No random-frame validation claims; inspect group-aware public model provenance.'),
 ('C07','Public/private split random by image, not grouped.', ['comment:3537207'],'validation','Public feedback from related frames is correlated and no clean generalization estimate.'),
 ('C08','Organizer allows public pretrained weights if credited and available.', ['comment:3553774'],'policy','Use twelve public weights and retain source/model manifests.'),
 ('C09','Final code rerun on renamed/shuffled inputs and unseen images; no per-case leaderboard probing.', ['comment:3553781'],'policy','Content-addressed canonicalization; no filename/order lookup or per-case offsets.'),
 ('C10','Global constants and manual calibration have nuanced host permission; automated inference still required.', ['comment:3554106','comment:3554090','comment:3553774'],'policy','Use no manual test labels to avoid relying on conflicting rule interpretations.'),
]
rows=[]
for cid,claim,ids,category,action in claims:
 src=[records[x] for x in ids]
 rows.append(dict(claim_id=cid,claim=claim,source_record_ids=ids,source_urls=[x['source_url'] for x in src],
                  authors=list(dict.fromkeys(x['author'] for x in src)),category=category,evidence_kind='host_clarification',
                  role_verification='Organizer names corroborated by live official Contact/Organizers page; host-list API unavailable',
                  evaluation=None,proposed_experiment=action))
(root/'evidence.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
print('claims',len(rows),'all_record_ids_verified',True)
