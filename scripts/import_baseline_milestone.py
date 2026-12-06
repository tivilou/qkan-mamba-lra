"""Verify an exchange milestone, then project its compact results to the portal."""
import argparse
from collections import defaultdict
import hashlib
import http.client
import math
from pathlib import Path
import ssl
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments.baseline_delivery.common import atomic_json, read
from experiments.baseline_delivery.exchange_config import load
from experiments.baseline_delivery.milestone import metric
from scripts.exchange_artifacts import safe_path
import json

EVIDENCE = Path('docs/evidence/baseline-milestone.json')
MODELS = {'transformer':'Transformer','mamba1':'Mamba1','mega':'MEGA','s5':'S5','s4d_minimal':'S4D minimal'}
TASKS = {'listops','text','image','pathfinder','retrieval'}


def fetcher():
    settings=load(); origin=urlsplit(settings['PROJECT_EXCHANGE_URL'])
    context=ssl.create_default_context(cafile=settings['PROJECT_EXCHANGE_CA_FILE'])
    def get(path):
        connection=http.client.HTTPSConnection(origin.hostname,origin.port,context=context,timeout=20)
        try:
            connection.request('GET','/files/'+safe_path(path),
                               headers={'Authorization':'Bearer '+settings['PROJECT_EXCHANGE_TOKEN']})
            response=connection.getresponse(); body=response.read(2*1024*1024+1)
            if response.status!=200 or len(body)>2*1024*1024:
                raise ValueError(f'Exchange snapshot not available or too large: HTTP {response.status}')
            return body
        finally:
            connection.close()
    return get


def sha(body):
    return hashlib.sha256(body).hexdigest()


def hash_value(value,length=64):
    if not isinstance(value,str) or len(value)!=length or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('Malformed provenance hash')
    return value


def verified(get, snapshot):
    target=safe_path('qkan-mamba/baseline-milestone/'+snapshot)
    if target.count('/')!=2:
        raise ValueError('Supply one snapshot ID')
    receipt_raw=get(target+'/delivery.json'); receipt=json.loads(receipt_raw)
    if receipt['target_dir']!=target or receipt['status']!='uploaded':
        raise ValueError('Snapshot does not have a final delivery receipt')
    entries={item['path']:item for item in receipt['files']}
    if len(entries)!=len(receipt['files']):
        raise ValueError('Duplicate return receipt')
    for path,item in entries.items():
        if item['status']!='verified' or item['receipt']!=dict(path=target+'/'+safe_path(path),
                size_bytes=item['size_bytes'],sha256=hash_value(item['sha256'])):
            raise ValueError('Incomplete return receipts')
    def small(path):
        raw=get(target+'/'+path)
        if entries[path]['size_bytes']!=len(raw) or entries[path]['sha256']!=sha(raw):
            raise ValueError('Returned file hash differs: '+path)
        return json.loads(raw)
    bundle=small('results.json')
    if (bundle['schema']!='qkan-baseline-milestone.v1' or bundle['snapshot']!=snapshot
            or not snapshot.startswith(safe_path(bundle['suite'])+'--')
            or bundle['manifest_sha256']!=entries['suite.json']['sha256']):
        raise ValueError('Milestone identity differs')
    manifest=small('suite.json')
    jobs={j['id']:j for j in manifest['jobs']}
    exported=[]
    for row in bundle['results']:
        model,task,seed=row['model'],row['task'],row['seed']
        name=row['job']
        if model not in MODELS or task not in TASKS or type(seed) is not int or name!=f'{model}-{task}-s{seed}':
            raise ValueError('Invalid job identity')
        summary_path=f'jobs/{name}/summary.json'
        original=small(summary_path)
        trace=small(f'jobs/{name}/trace-validation.json')
        if (original['formal'] is not True or original['synthetic'] is not False or trace['passed'] is not True
                or row['summary_sha256']!=entries[summary_path]['sha256']
                or original['config_sha256']!=jobs[name]['config_sha256']
                or any(row[k]!=original[k] for k in ('model','task','seed','config_sha256','source_revision',
                    'data_hashes','optimizer_steps','best_epoch','training_seconds'))):
            raise ValueError('Formal result does not match the manifest: '+name)
        for split in ('test','validation'):
            value=row[split]
            if (value!=metric(original[split]) or type(value['accuracy']) not in (int,float)
                    or not 0<=value['accuracy']<=1 or type(value['loss']) not in (int,float)
                    or not math.isfinite(value['loss']) or type(value['samples']) is not int or value['samples']<=0):
                raise ValueError('Invalid metric: '+name)
        if not math.isfinite(row['training_seconds']) or row['training_seconds']<0:
            raise ValueError('Invalid training time')
        hashes={key:hash_value(v) for key,v in row['data_hashes'].items() if key in ('train','val','test')}
        if set(hashes)!={'train','val','test'}:
            raise ValueError('Missing split identities')
        config=small(f'jobs/{name}/config.json')
        from experiments.baseline_delivery.common import fingerprint
        if fingerprint(config)!=original['config_sha256'] or any(config[k]!=row[k] for k in ('epochs','protocol_sha256')):
            raise ValueError('Configuration evidence differs: '+name)
        exported.append(dict(job=name,model=model,task=task,seed=seed,
            epochs=int(row['epochs']),best_epoch=int(row['best_epoch']),optimizer_steps=int(row['optimizer_steps']),
            config_sha256=hash_value(row['config_sha256']),summary_sha256=hash_value(row['summary_sha256']),
            source_revision=hash_value(row['source_revision'],40),data_hashes=hashes,
            protocol_sha256=hash_value(row['protocol_sha256']),training_seconds=row['training_seconds'],
            validation=row['validation'],test=row['test']))
    for name in bundle['unfinished']:
        if name not in jobs:
            raise ValueError('Unfinished job outside roster')
    ids=[row['job'] for row in exported]+bundle['unfinished']
    if len(ids)!=len(set(ids)) or set(ids)!=set(jobs) or bundle['total_jobs']!=len(ids) or not exported:
        raise ValueError('Milestone does not account for the original roster')
    return dict(schema='qkan-reviewed-baseline-milestone.v1',suite=bundle['suite'],snapshot=snapshot,
        receipt_sha256=sha(receipt_raw),manifest_sha256=bundle['manifest_sha256'],total_jobs=len(ids),
        unfinished=bundle['unfinished'],results=exported)


def findings(bundle):
    groups=defaultdict(list)
    for row in bundle['results']:
        key=(row['task'],row['seed'],row['epochs'],row['protocol_sha256'],tuple(sorted(row['data_hashes'].items())))
        groups[key].append(row)
    lines=[]
    for (task,seed,*_),rows in sorted(groups.items()):
        best=max(row['test']['accuracy'] for row in rows)
        leaders='、'.join(MODELS[row['model']] for row in rows if row['test']['accuracy']==best)
        lines.append(f'{task}（seed {seed}，有结果 {len(rows)} 个）：{leaders} {best:.2%}，'
                     + ('为组内已回传的最高测试准确率。' if len(rows)>1 else '只有一项，暂不排名。'))
    return lines


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot',help='Exchange snapshot run ID')
    args=parser.parse_args(argv)
    bundle=verified(fetcher(),args.snapshot)
    destination=ROOT/EVIDENCE
    if destination.exists():
        old=read(destination)
        previous={row['job']:row['summary_sha256'] for row in old['results']}
        incoming={row['job']:row['summary_sha256'] for row in bundle['results']}
        if old['suite']!=bundle['suite'] or any(incoming.get(k)!=v for k,v in previous.items()):
            raise ValueError('Existing evidence differs; review before replacing')
    atomic_json(destination,bundle)
    from scripts.refresh_portal import refresh_results
    refresh_results()
    print(f"核验并导入 {len(bundle['results'])}/{bundle['total_jobs']} 项；仍无结果："+', '.join(bundle['unfinished']))
    for line in findings(bundle): print(line)
    print('单 seed 描述性比较，不报告跨 seed 方差或显著性。')


if __name__=='__main__':
    main()
