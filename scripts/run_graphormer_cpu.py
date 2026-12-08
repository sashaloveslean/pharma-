"""Run a small author sample on CPU. This is a smoke test, not held-out validation."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
UP=ROOT/'data/external/Graphormer-RT'
OUT=ROOT/'reports/graphormer_rt_cpu'

def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--metadata',type=Path)
    parser.add_argument('--predict-only',action='store_true')
    options=parser.parse_args()
    if options.out: OUT=options.out.resolve()
    OUT.mkdir(exist_ok=True,parents=True)
    subprocess.run([str(ROOT/'.venv-graphormer/bin/python'),str(ROOT/'scripts/prepare_graphormer_cpu_runtime.py')],check=True)
    rows=list(csv.reader(options.input.read_text().splitlines())) if options.input else list(csv.reader((UP/'sample_data/finetune_0003_RP.csv').read_text().splitlines()))[:4]
    sample=OUT/'smoke_input.csv'
    with sample.open('w') as f:csv.writer(f).writerows(rows)
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(['/tmp',str(UP/'fairseq'),str(UP)]),
        _PYTHON_SYSCONFIGDATA_NAME='_graphormer_sysconfig',GRAPHORMER_RT_INPUT=str(sample),MPLCONFIGDIR='/tmp/graphormer-mpl',DGLBACKEND='pytorch',DGL_DOWNLOAD_DIR='/tmp/graphormer-dgl',
        XDG_CACHE_HOME='/tmp/graphormer-cache',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    args=[str(ROOT/'.venv-graphormer/bin/python'), 'evaluate.py','--user-dir','../../graphormer',
        '--num-workers','0','--user-data-dir','rp_test','--dataset-name','RT_test',
        '--task','graph_prediction','--criterion','rmse','--arch','graphormer_base',
        '--encoder-layers','8','--encoder-embed-dim','512','--encoder-ffn-embed-dim','512',
        '--encoder-attention-heads','64','--freeze-level','-4','--mlp-layers','5',
        '--batch-size','2','--num-classes','1','--save-path',str(OUT/'smoke_predictions_minutes.csv'),
        '--save-dir',str(ROOT/'models/graphormer_rt'),'--split','train','--cpu']
    if options.metadata: env['GRAPHORMER_RT_METADATA']=str(options.metadata.resolve())
    if options.predict_only: env['GRAPHORMER_PREDICT_ONLY']='1'
    start=time.monotonic()
    with (OUT/'run.log').open('w') as log:
        process=subprocess.run(args,cwd=UP/'graphormer/evaluate',env=env,stdout=log,stderr=subprocess.STDOUT)
    result={'returncode':process.returncode,'wall_seconds':time.monotonic()-start,'rows_requested':len(rows),
        'scope':'unlabelled research prediction; no accuracy metrics' if options.predict_only else 'author sample smoke test; training overlap unknown; not accuracy validation',
        'device':'cpu','production_updated':False}
    (OUT/'run_status.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    raise SystemExit(process.returncode)

if __name__=='__main__':main()
