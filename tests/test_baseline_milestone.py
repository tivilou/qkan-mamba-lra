import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from experiments.baseline_delivery.common import atomic_json, digest, fingerprint, read
from experiments.baseline_delivery.milestone import stage
from scripts import import_baseline_milestone as importer, refresh_portal
from scripts.exchange_artifacts import prepare


class MilestoneTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name).resolve()
        self.suite=self.root/'runs/original'
        self.directory=self.suite/'milestones/original--snapshot'
        self.directory.mkdir(parents=True)
        self.jobs=[]
        states={}
        for model in ('s5','mega'):
            name=model+'-retrieval-s42'; folder=self.suite/'jobs'/name
            config=dict(model=model,task='retrieval',seed=42,source_revision='a'*40,
                        epochs=100,data_hashes={key:'b'*64 for key in ('train','val','test')},protocol_sha256='c'*64)
            job=dict(id=name,config_sha256=fingerprint(config)); self.jobs.append(job)
            atomic_json(folder/'config.json',config)
            states[name]=dict(state='paused' if model=='s5' else 'computed')
            pointer=folder/'checkpoints/latest.json'
            generation=pointer.with_name('step-7.pkl' if model=='s5' else 'step-7.pt')
            pointer.parent.mkdir(); generation.write_bytes(b'checkpoint')
            atomic_json(pointer,dict(schema='qkan-s5-checkpoint.v1' if model=='s5' else 'qkan-training-checkpoint.v1',
                file=generation.name,step=7,sha256=digest(generation),contract='fixture'))
            if model=='mega':
                best=folder/'best-model.pt'; best.write_bytes(b'weights')
                atomic_json(folder/'environment.json',{})
                atomic_json(folder/'trace-validation.json',dict(passed=True,checkpoint_sha256=digest(best)))
                atomic_json(folder/'summary.json',dict(formal=True,synthetic=False,contract='fixture',
                    config_sha256=job['config_sha256'],optimizer_steps=7,best_epoch=0,training_seconds=2.5,
                    best_weights_sha256=digest(best),test=dict(accuracy=0.75,loss=0.5,samples=12),
                    validation=dict(accuracy=0.8,loss=0.5,samples=10),**config))
        atomic_json(self.suite/'suite.json',dict(jobs=self.jobs))
        atomic_json(self.suite/'status.json',states)
        atomic_json(self.suite/'mamba-input.json',dict(source_revision='a'*40))

    def staged(self):
        with patch('scripts.exchange_artifacts.subprocess.run') as run:
            run.return_value.stdout='a'*40
            report=stage(self.root,self.suite,self.directory,self.jobs)
        return report

    def test_partial_stage_keeps_original_checkpoint_and_backs_up_full_state(self):
        before={str(p):digest(p) for p in (self.suite/'jobs').rglob('*') if p.is_file()}
        report=self.staged()
        self.assertEqual(report['unfinished'],['s5-retrieval-s42'])
        self.assertEqual(report['recovery']['s5-retrieval-s42']['step'],7)
        self.assertEqual(report['results'][0]['test']['accuracy'],0.75)
        self.assertTrue((self.directory/'jobs/s5-retrieval-s42/checkpoints/step-7.pkl').is_file())
        self.assertEqual(before,{str(p):digest(p) for p in (self.suite/'jobs').rglob('*') if p.is_file()})
        self.assertFalse((self.directory/'compute-complete.json').exists())

    def test_running_or_bad_checkpoint_prevents_staging(self):
        checkpoint=self.suite/'jobs/s5-retrieval-s42/checkpoints/step-7.pkl'
        checkpoint.write_bytes(b'invalid')
        with self.assertRaisesRegex(ValueError,'checkpoint hash mismatch'):
            self.staged()
        status=read(self.suite/'status.json'); status['s5-retrieval-s42']['state']='running'
        atomic_json(self.suite/'status.json',status)
        with self.assertRaisesRegex(ValueError,'running job'):
            self.staged()

    def test_import_only_verified_formal_rows_and_preserve_history(self):
        self.staged()
        receipt=read(self.directory/'delivery.json'); receipt['status']='uploaded'
        for row in receipt['files']:
            row.update(status='verified',receipt=dict(path=receipt['target_dir']+'/'+row['path'],
                       size_bytes=row['size_bytes'],sha256=row['sha256']))
        def get(path):
            name=path.removeprefix(receipt['target_dir']+'/')
            return json.dumps(receipt).encode() if name=='delivery.json' else (self.directory/name).read_bytes()
        bundle=importer.verified(get,self.directory.name)
        self.assertNotIn('recovery',bundle)
        self.assertNotIn('local_path',str(bundle))
        historical=refresh_portal.results_projection()['baselines']
        for path in ('docs/evidence/historical-results.json','docs/text_task_pilot_results.md'):
            (self.root/path).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(refresh_portal.ROOT/path,self.root/path)
        atomic_json(self.root/importer.EVIDENCE,bundle)
        with patch.object(refresh_portal,'ROOT',self.root):
            data=refresh_portal.results_projection()
        self.assertEqual(data['baselines'][:len(historical)],historical)
        self.assertEqual(data['baselines'][-1]['metrics']['test_accuracy'],'75.00%')
        self.assertIn('只有一项',data['formal_baseline']['findings'][0])
        receipt['files'][0]['status']='pending'
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            importer.verified(get,self.directory.name)


if __name__=='__main__':
    unittest.main()
