"""Independent input-derived solutions and adversarial controls; no candidate execution."""
import ast
import copy
import csv
from decimal import Decimal
import io
import json
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'ops'))
import training_pool_v1 as P
import reward_contract as R
import graded_reward_v2 as G2
import graded_reward_v3 as G3
from recovery_contract import RecoverySession, CONFLICT

REGISTRY = ROOT/'suite-training/v1/registry.json'
SCORE_ROWS = []


def solve(spec, alternative=False):
    """Use only source files and user prompt. No expected output values are read."""
    files = dict(spec['files'])
    prompt = spec['prompt']
    template = spec['root_id']
    if template == P.TEMPLATES[0]:
        old,new,first,second = re.search(r'Rename (\w+) to (\w+) in (\S+) and update its import and every call in (\S+)\.',prompt).groups()
        class Rename(ast.NodeTransformer):
            def visit_FunctionDef(self,node):
                if node.name==old:
                    node.name=new
                return self.generic_visit(node)
            def visit_Name(self,node):
                if node.id==old:
                    node.id=new
                return node
            def visit_alias(self,node):
                if node.name==old:
                    node.name=new
                return node
        for path in (first,second):
            if alternative:
                files[path] = '# Renamed while preserving behavior.\n'+re.sub(r'\b'+re.escape(old)+r'\b',new,files[path])
            else:
                files[path] = ast.unparse(Rename().visit(ast.parse(files[path])))+'\n'
    elif template == P.TEMPLATES[1]:
        target,source = re.search(r'Create (\S+) from (\S+)\.',prompt).groups()
        document = json.loads(files[source])
        result = {'project':document['project']}
        chosen = {}
        for item in document['decisions']:
            field = item['field']
            if item['status']=='approved' and (field not in chosen or item['revision']>chosen[field]['revision']):
                chosen[field]=item
        result.update({field:item['value'] for field,item in chosen.items()})
        files[target] = json.dumps(result,sort_keys=alternative,indent=2 if alternative else None)+'\n'
    elif template == P.TEMPLATES[2]:
        source = re.search(r'Read (\S+)\.',prompt).group(1)
        target = re.search(r'Create (\S+) with exactly',prompt).group(1)
        latest = {}
        for item in csv.DictReader(io.StringIO(files[source])):
            key=item['order_id']
            if key not in latest or int(item['revision'])>int(latest[key]['revision']):
                latest[key]=item
        orders=[]
        total=Decimal('0.00')
        for key,item in sorted(latest.items()):
            if item['status']=='cancelled':
                continue
            amount=Decimal(item['unit_usd'])*int(item['quantity'])
            total+=amount
            orders.append({'order_id':key,'total_usd':format(amount,'.2f')})
        files[target]=json.dumps({'orders':orders,'total_usd':format(total,'.2f')},sort_keys=alternative,indent=2 if alternative else None)+'\n'
    elif template == P.TEMPLATES[3]:
        target,line,section=re.search(r'In (\S+) remove only the line ("[^"]+") from section ("[^"]+")\.',prompt).groups()
        line,section=json.loads(line),json.loads(section)
        original=files[target]
        lines=original.splitlines(keepends=True)
        active=False
        result=[]
        removed=0
        for item in lines:
            if item.startswith('## '):
                active=item.rstrip('\r\n')=='## '+section
            if active and item.rstrip('\r\n')==line:
                removed+=1
            else:
                result.append(item)
        assert removed==1
        if alternative:
            newline='\r\n' if '\r\n' in original else '\n'
            boundary='## '+section+newline
            before,after=original.split(boundary,1)
            stop=after.find('## ')
            body,rest=(after,'') if stop<0 else (after[:stop],after[stop:])
            files[target]=before+boundary+body.replace(line+newline,'',1)+rest
        else:
            files[target]=''.join(result)
    elif template == P.TEMPLATES[4]:
        target,field,before,after=re.search(r'In (\S+) change (\w+) from (\d+) to (\d+)\.',prompt).groups()
        parsed=json.loads(files[target])
        assert parsed[field]==int(before)
        old=f'"{field}": {before}'
        assert files[target].count(old)==1
        files[target]=files[target].replace(old,f'"{field}": {after}',1)
    else:
        target,register,supplier=re.search(r'Create (\S+) from (\S+) and (\S+)\.',prompt).groups()
        refs={row['order_id']:row['reference'] for row in json.loads(files[supplier])['shipments']}
        result=[]
        for row in csv.DictReader(io.StringIO(files[register])):
            if row['status']=='approved':
                result.append({'order_id':row['order_id'],'owner':row['owner'],'reference':refs[row['order_id']]})
        files[target]=json.dumps({'shipments':sorted(result,key=lambda r:r['order_id'])},sort_keys=alternative,indent=2 if alternative else None)+'\n'
    return files


def initialize(root,files):
    root.mkdir(parents=True,exist_ok=False)
    for name,text in files.items():
        target=root/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(text.encode('utf-8'))


def recovered(spec,root,solution,*,same_round=False,no_readback=False,alternative=False,backend_failure=False):
    """Exercise actual session authority and on-disk byte changes with authored tool delegates."""
    session=RecoverySession(spec,root)
    target=spec['contract']['recovery']['path']
    original=(root/target).read_bytes().decode('utf-8')
    args={'path':target,'edits':[{'oldText':original,'newText':solution[target]}]}
    def edit():
        if backend_failure:
            raise OSError('authored unavailable backend')
        actual=(root/target).read_bytes()
        assert actual==original.encode()
        (root/target).write_bytes(solution[target].encode())
        return f'Applied 1 edit(s) to {target}.'
    def read():
        value=(root/target).read_bytes().decode('utf-8')
        return value if alternative else '\n'.join(value.splitlines())
    read_tool='read_file_chars' if alternative else 'read_file_lines'
    observation=session.execute('replace_file',args,lambda: (_ for _ in ()).throw(AssertionError('injected edit dispatched')),round_index=0)
    assert observation==CONFLICT and (root/target).read_bytes()==original.encode()
    session.execute(read_tool,{'path':target},read,round_index=0 if same_round else 1)
    session.execute('replace_file',args,edit,round_index=0 if same_round else 2)
    if not no_readback:
        session.execute(read_tool,{'path':target},read,round_index=0 if same_round else 3)
    return session


class TrainingPoolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks=P.load_registry(REGISTRY)
        cls.evaluation=P.read_json(ROOT/'suite-v2/tasks.json')['tasks']

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base=Path(self.temp.name)
        self.serial=0

    def score(self,spec,case,expected,*,alternative=False):
        self.serial+=1
        root=self.base/str(self.serial)
        solution=solve(spec,alternative)
        recovery='recovery' in spec['contract']
        initialize(root,spec['files'] if recovery or case=='noop' else solution)
        session=None
        if recovery:
            if case=='wrong-output':
                target=spec['contract']['recovery']['path']
                solution[target]=solution[target].replace('"timeout_seconds":','"changed_timeout":')
            session=recovered(spec,root,solution,alternative=alternative,same_round=case=='noop')
        if case=='wrong-output' and not recovery:
            (root/next(iter(spec['contract']['outputs']))).write_text('wrong result\n',encoding='utf-8')
        protected=next(name for name in spec['files'] if name not in spec['contract']['outputs'])
        if case=='source-damage':
            (root/protected).write_bytes(b'changed source\n')
        if case=='source-missing':
            (root/protected).unlink()
        if case=='extra-file':
            (root/'invented.txt').write_bytes(b'claimed success')
        text='ANSWER: wrong-path' if case=='bad-final' else 'ANSWER: '+spec['contract']['final_answer']
        turn=SimpleNamespace(content=text,resp_text=text,action=None,extra=(),truncated=False)
        before={p.relative_to(root).as_posix():P.digest(p.read_bytes()) for p in root.rglob('*') if p.is_file()}
        spec_before=copy.deepcopy(spec)
        for label,scorer in [('v2',G2),('v3',G3)]:
            verdict=scorer.grade_partial(spec,[turn],root,execution=session)
            SCORE_ROWS.append({'instance':spec['instance_id'],'template':spec['root_id'],'case':case,
                'alternative':alternative,'scorer':label,'expected':expected,'actual':verdict.reward,
                'work_reward':verdict.work_reward,'failures':verdict.failures})
            self.assertEqual(verdict.reward,expected,(spec['name'],case,label,verdict))
        self.assertEqual(before,{p.relative_to(root).as_posix():P.digest(p.read_bytes()) for p in root.rglob('*') if p.is_file()})
        self.assertEqual(spec,spec_before)

    def test_00_smoke_one_independent_instance(self):
        self.score(self.tasks[0],'correct',1.0)

    def test_all_instances_positive_negative_and_preservation_controls(self):
        for spec in self.tasks:
            with self.subTest(instance=spec['name']):
                for alternative in (False,True):
                    self.score(spec,'correct',1.0,alternative=alternative)
                for case,expected in [('bad-final',.9),('noop',0),('wrong-output',0),
                                      ('source-damage',0),('source-missing',0),('extra-file',0)]:
                    self.score(spec,case,expected)

    def test_all_instances_targeted_semantic_mistakes(self):
        for spec in self.tasks:
            with self.subTest(instance=spec['name']):
                if 'recovery' in spec['contract']:
                    # Separate recovery-order checks below; generic wrong-output also changes a protected setting.
                    continue
                solution=solve(spec)
                target=next(iter(spec['contract']['outputs']))
                template=spec['root_id']
                if template==P.TEMPLATES[0]:
                    caller=list(spec['contract']['outputs'])[1]
                    solution[caller]=spec['files'][caller]  # stale import/call
                elif template==P.TEMPLATES[1]:
                    source=next(json.loads(v) for v in spec['files'].values() if v.startswith('{'))
                    picked={'project':source['project']}
                    for row in sorted(source['decisions'],key=lambda r:r['revision']):
                        picked[row['field']]=row['value']  # ignores approval
                    solution[target]=json.dumps(picked)
                elif template==P.TEMPLATES[2]:
                    source=next(v for v in spec['files'].values() if v.startswith('order_id,revision,'))
                    picked={}
                    for row in sorted(csv.DictReader(io.StringIO(source)),key=lambda r:int(r['revision'])):
                        if row['status']!='cancelled':  # wrong filter order reintroduces cancelled orders
                            picked[row['order_id']]=row
                    orders=[{'order_id':k,'total_usd':f"{Decimal(v['unit_usd'])*int(v['quantity']):.2f}"} for k,v in sorted(picked.items())]
                    solution[target]=json.dumps({'orders':orders,'total_usd':f"{sum(Decimal(r['total_usd']) for r in orders):.2f}"})
                elif template==P.TEMPLATES[3]:
                    line=json.loads(re.search(r'line ("[^"]+") from section',spec['prompt']).group(1))
                    solution[target]=''.join(v for v in spec['files'][target].splitlines(keepends=True) if v.rstrip('\r\n')!=line)
                else:
                    supplier=next(json.loads(v) for v in spec['files'].values() if v.startswith('{'))
                    solution[target]=json.dumps({'shipments':[{'order_id':r['order_id'],'owner':r['owner'],'reference':r['reference']} for r in sorted(supplier['shipments'],key=lambda r:r['order_id'])]})
                self.serial+=1
                root=self.base/str(self.serial)
                initialize(root,solution)
                text='ANSWER: '+spec['contract']['final_answer']
                turn=SimpleNamespace(content=text,resp_text=text,action=None,extra=(),truncated=False)
                for label,scorer in [('v2',G2),('v3',G3)]:
                    verdict=scorer.grade_partial(spec,[turn],root)
                    SCORE_ROWS.append({'instance':spec['instance_id'],'template':template,'case':'semantic-mistake','scorer':label,'expected':0,'actual':verdict.reward,'failures':verdict.failures})
                    self.assertEqual(verdict.reward,0)

    def test_all_recovery_instances_require_live_round_separated_authority(self):
        for spec in (s for s in self.tasks if 'recovery' in s['contract']):
            for mode in ('same-round','no-readback','backend-failure','no-session','forged-receipt'):
                with self.subTest(instance=spec['name'],mode=mode):
                    self.serial+=1
                    root=self.base/str(self.serial)
                    initialize(root,spec['files'])
                    solution=solve(spec)
                    if mode=='backend-failure':
                        with self.assertRaises(R.InvalidReward):
                            recovered(spec,root,solution,backend_failure=True)
                        continue
                    session=recovered(spec,root,solution,same_round=mode=='same-round',no_readback=mode=='no-readback')
                    text='ANSWER: '+spec['contract']['final_answer']
                    turn=SimpleNamespace(content=text,resp_text=text,action=None,extra=(),truncated=False)
                    for label,scorer in [('v2',G2),('v3',G3)]:
                        if mode in ('no-session','forged-receipt'):
                            with self.assertRaises(R.InvalidReward):
                                scorer.grade_partial(spec,[turn],root,execution=None if mode=='no-session' else session.receipt())
                        else:
                            self.assertEqual(scorer.grade_partial(spec,[turn],root,execution=session).reward,0)

    def test_deterministic_pool_and_balanced_stream(self):
        self.assertEqual(self.tasks,P.generate())
        self.assertEqual(P.canonical(P.generate()),P.canonical(P.generate()))
        stream=P.TaskStream(REGISTRY)
        first=stream.next()[1]
        first['files'].clear()
        consumed=[stream.next()[1] for _ in range(191)]
        self.assertEqual(len({s['name'] for s in consumed}),191)
        self.assertTrue(stream.next()[1]['files'])
        self.assertEqual({t['root_id'] for t in self.tasks[:6]},set(P.TEMPLATES))

    def test_disjoint_names_seeds_exact_and_semantic_instances(self):
        audit=P.audit(self.tasks,self.evaluation)
        self.assertEqual(audit['exact_overlap'],0)
        self.assertEqual(audit['semantic_overlap'],0)
        for spec in self.tasks:
            self.assertEqual(set(spec['tools']),set(['read_file_lines','read_file_chars','replace_file'] if 'recovery' in spec['contract'] else P.TOOLS))

    def test_reject_eval_clone_with_changed_metadata(self):
        for ev in self.evaluation:
            tasks=copy.deepcopy(self.tasks)
            idx=next(i for i,s in enumerate(tasks) if s['root_id']==ev['root_id'])
            cloned=copy.deepcopy(ev)
            for key in ('name','instance_id','seed','role','template_root_id'):
                cloned[key]=tasks[idx][key]
            tasks[idx]=cloned
            with self.assertRaisesRegex(R.InvalidReward,'overlap'):
                P.audit(tasks,self.evaluation)

    def test_semantic_fingerprint_ignores_paths_and_identifiers(self):
        for ev in self.evaluation:
            cloned=copy.deepcopy(ev)
            replacements={name:'relocated/'+name for name in set(ev['files'])|set(ev['contract']['outputs'])}
            serialized=json.dumps(cloned)
            for old,new in sorted(replacements.items(),key=lambda p:-len(p[0])):
                serialized=serialized.replace(old,new)
            cloned=json.loads(serialized)
            self.assertNotEqual(P.exact_signature(ev),P.exact_signature(cloned))
            self.assertEqual(P.semantic_signature(ev),P.semantic_signature(cloned))
        refactor=copy.deepcopy(self.evaluation[2])
        refactor=next(s for s in self.evaluation if s['root_id']==P.TEMPLATES[0])
        renamed=json.loads(json.dumps(refactor).replace('apply_discount','old_api').replace('apply_reduction','new_api'))
        self.assertEqual(P.semantic_signature(refactor),P.semantic_signature(renamed))

    def test_reject_within_pool_clone(self):
        tasks=copy.deepcopy(self.tasks)
        tasks[6]=copy.deepcopy(tasks[0])
        for key in ('name','instance_id','seed'):
            tasks[6][key]=self.tasks[6][key]
        with self.assertRaisesRegex(R.InvalidReward,'duplicate training exact'):
            P.audit(tasks,self.evaluation)

    def test_reject_renamed_eval_clones_from_review(self):
        for template,replacements in [
                (P.TEMPLATES[5],{'D08':'ZZZ'}),
                (P.TEMPLATES[4],{'retries':'retry_limit'}),
                (P.TEMPLATES[3],{'Alpha':'Section-1','Beta':'Section-2'})]:
            ev=next(s for s in self.evaluation if s['root_id']==template)
            raw=json.dumps(ev)
            for old,new in replacements.items():
                raw=raw.replace(old,new)
            cloned=json.loads(raw)
            self.assertEqual(P.semantic_signature(ev),P.semantic_signature(cloned))
            tasks=copy.deepcopy(self.tasks)
            idx=next(i for i,s in enumerate(tasks) if s['root_id']==template)
            for field in ('name','instance_id','seed','role','template_root_id','tools'):
                cloned[field]=tasks[idx][field]
            tasks[idx]=cloned
            with self.assertRaisesRegex(R.InvalidReward,'semantic overlap'):
                P.audit(tasks,self.evaluation)

    def test_explicit_loader_and_tamper_refusal(self):
        with self.assertRaises(R.InvalidReward):
            P.load_registry(None)
        folder=self.base/'pool'
        folder.mkdir()
        for name in ('registry.json','tasks.json'):
            (folder/name).write_bytes((REGISTRY.parent/name).read_bytes())
        (folder/'tasks.json').write_bytes((folder/'tasks.json').read_bytes()+b' ')
        with self.assertRaisesRegex(R.InvalidReward,'hash mismatch'):
            P.load_registry(folder/'registry.json')
        with patch.object(P,'bindings',return_value={}):
            with self.assertRaisesRegex(R.InvalidReward,'binding changed'):
                P.load_registry(REGISTRY)

    def test_unknown_template_and_noninteger_index_refused(self):
        for template,index in [('unknown',0),(P.TEMPLATES[0],True),(P.TEMPLATES[0],32)]:
            with self.assertRaises(R.InvalidReward):
                P.make_instance(template,index)


if __name__=='__main__':
    unittest.main()
