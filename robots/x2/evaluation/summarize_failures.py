"""Save the actual failed clips and termination reasons after full evaluation."""
from pathlib import Path
from collections import Counter
import csv,json,time
P=Path(__file__).resolve().parents[1]
folder=P/'local_artifacts/runs/paper_full_320k/evaluation_full_dataset'
while not (folder/'result.json').exists():time.sleep(1)
result=json.loads((folder/'result.json').read_text())
assert result['status']=='completed' and result['clips_completed']==129307
with (folder/'clips.csv').open() as f:
 reader=csv.DictReader(f);fields=reader.fieldnames;failed=[r for r in reader if r['complete_without_physical_termination']=='0']
with (folder/'failed_clips.csv').open('w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(failed)
summary=dict(total_clips=129307,failed_clips=len(failed),completed_clips=result['complete_without_physical_termination'],termination_reason_counts=dict(Counter(term for r in failed for term in r['termination_terms'].split('|') if term)),scope='Training-library evaluation under the height and tilt criteria; not real-robot or held-out validation')
assert summary['failed_clips']+summary['completed_clips']==129307
(folder/'failure_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary),flush=True)
