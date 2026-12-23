# Summarize complete, disjoint folds only. Give one or more done.json files.
import json, sys
from pathlib import Path
from collections import defaultdict
import numpy as np

def summarize(paths):
    groups = defaultdict(dict)
    for path in paths:
        x = json.loads(Path(path).read_text(encoding='utf8'))
        assert x['epochs']==len(x['epochs_data'])==20
        options = {k:v for k,v in x['options'].items() if k not in ('seed','fold')}
        key = (json.dumps(options,sort_keys=True),x['worker'],x['kernel'])
        runs = groups[key]
        index = x['seed'],x['fold']
        assert index not in runs
        x['_dir']=str(Path(path).parent)
        runs[index] = x
    for key,runs in groups.items():
        op = json.loads(key[0])
        openbmi = op['dataset']=='open'
        n = 6 if openbmi else 3
        stats = []
        for seed in [42,17,101]:
            scores = {}
            counts = np.zeros(3)
            trials = 0
            for fold in range(1,n+1):
                run = runs[seed,fold]
                for item in run['subjects']:
                    if item['split']!='hold': continue
                    subject = int(item['subject'])
                    assert subject not in scores
                    scores[subject] = item['ba']
                for epoch in run['epochs_data']:
                    counts += [epoch[k] for k in ('events','weight_changes','residue_changes')]
                with np.load(Path(run['_dir'])/'trace1.npz') as z:
                    trials += len(z['order'])*20
            assert set(scores)==set(range(1,55 if openbmi else 10))
            stats.append([100*np.mean(list(scores.values())),100*counts[0]/trials,
                          *(counts[1:]/(trials if openbmi else n))])
        print(key[0], 'BA %, events %, code and residual changes', 'per trial' if openbmi else 'per run')
        print('mean',np.mean(stats,axis=0),'sample SD',np.std(stats,axis=0,ddof=1))

if __name__=='__main__':
    paths=[f for arg in sys.argv[1:] for f in (Path(arg).rglob('done.json') if Path(arg).is_dir() else [Path(arg)])]
    if not paths: raise SystemExit('Pass a directory of completed runs or done.json files')
    summarize(paths)
