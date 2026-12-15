"""Offline-only qualification of the explicit Mission3 pool; no model libraries."""
import argparse
import builtins
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'ops'))
sys.path.insert(0,str(ROOT/'tests'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    curriculum = json.loads(args.registry.read_text(encoding='utf-8')).get('schema') == 'public-contract-curriculum-v1'
    if curriculum and args.smoke:
        raise ValueError('curriculum requires full offline qualification')
    if not args.output.resolve().is_relative_to(ROOT/'runs/audits') or args.output.exists():
        raise ValueError('new receipt required within runs/audits')
    attempts=[]
    original_import=builtins.__import__
    forbidden={'torch','transformers','peft','llama_cpp','vllm','openai','anthropic'}
    if forbidden & set(sys.modules):
        raise RuntimeError('fresh offline process required')
    def no(operation):
        def reject(*a,**kw):
            attempts.append(operation)
            raise RuntimeError('offline qualification forbids '+operation)
        return reject
    def imports(name,*a,**kw):
        if name.split('.')[0] in forbidden:
            attempts.append('model-import:'+name)
            raise ImportError(name)
        return original_import(name,*a,**kw)
    files=[ROOT/'ops'/name for name in ('training_pool_v1.py','qualify_training_pool.py','reward_contract.py',
            'graded_reward.py','graded_reward_v2.py','graded_reward_v3.py','final_line_v2.py','final_line_v3.py','recovery_contract.py')]
    files += [ROOT/'tests/test_training_pool_v1.py',args.registry,args.registry.parent/'tasks.json',ROOT/'suite-v2/tasks.json']
    if curriculum:
        import training_curriculum
        files += [ROOT / p for p in training_curriculum.bindings()]
        files += [ROOT / 'tests/test_training_curriculum.py']
    hashes=lambda:{str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    before=hashes()
    with (patch('socket.socket.connect',no('network')),patch('socket.create_connection',no('network')),
          patch('subprocess.Popen',no('subprocess')),patch('builtins.__import__',imports)):
        if curriculum:
            import test_training_curriculum as tests
        else:
            import test_training_pool_v1 as tests
        tests.REGISTRY=args.registry.resolve()
        suite=(unittest.TestSuite([tests.TrainingPoolTests('test_00_smoke_one_independent_instance')])
               if args.smoke else unittest.defaultTestLoader.loadTestsFromTestCase(tests.CurriculumTests if curriculum else tests.TrainingPoolTests))
        result=unittest.TextTestRunner(verbosity=2).run(suite)
    unchanged=before==hashes()
    qualified=result.wasSuccessful() and not result.skipped and unchanged and not attempts
    receipt={'created_utc':datetime.now(timezone.utc).isoformat(),'scope':'one-instance smoke' if args.smoke else 'full pool offline qualification',
        'qualified':qualified,'tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
        'skipped':len(result.skipped),'external_attempts':attempts,'sources_unchanged':unchanged,'source_sha256':before,
        'score_checks':len(tests.SCORE_ROWS),'per_instance_score_evidence':tests.SCORE_ROWS,
        'model_runs':0,'training_runs':0,'trainer_wired':curriculum,'training_scorer_policy_pending':not curriculum}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as f:
        json.dump(receipt,f,indent=2)
    print(json.dumps({k:receipt[k] for k in ('qualified','tests','failures','errors','score_checks','external_attempts')}))
    return 0 if qualified else 1


if __name__=='__main__':
    raise SystemExit(main())
