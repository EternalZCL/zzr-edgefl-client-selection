"""Audit every registered completed zzr campaign without mixing protocols."""
import hashlib,json,subprocess,sys
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.repository import load_json,file_hash
from flbench.research import write_json

def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT)

if __name__=='__main__':
    checked=[];incomplete=[];failures=[]
    for path in sorted((ROOT/'agents/zzr/configs').glob('round*.json')):
        spec=load_json(path);rel=path.relative_to(ROOT).as_posix()
        commit=git('log','-1','--format=%H','--',rel).decode().strip()
        if not commit:raise ValueError('Uncommitted campaign')
        committed=json.loads(git('show',f'{commit}:{rel}'))
        assert committed==spec
        timestamp=datetime.fromisoformat(git('show','-s','--format=%cI',commit).decode().strip())
        for index,row in enumerate(spec['runs'],1):
            rid=f"zzr-{spec['campaign_id']}-{index:03d}";rp=ROOT/'agents/zzr/runs'/f'{rid}.json'
            if not rp.exists():incomplete.append(rid);continue
            r=load_json(rp);folder=ROOT/'artifacts'/rid
            assert r['owner']=='zzr' and r['stage']=='development' and r['evaluation_scope']=='search_validation'
            assert r['git_commit']==commit and datetime.fromisoformat(r['created_at'])>=timestamp
            assert r['protocol_hash']==spec['protocol_hash']
            assert r['seed']==row['seed'] and r['scenario']==row['scenario']
            source_config=git('show',f"{commit}:{row['config']}")
            config_variants={'git_blob':source_config,
                'git_blob_with_crlf_checkout':source_config.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')}
            matches=[name for name,content in config_variants.items() if hashlib.sha256(content).hexdigest()==r['config_hash']]
            assert matches, f'Config hash differs beyond Git checkout line endings: {rid}'
            assert r['artifact_sha256']==file_hash(ROOT/r['artifact_uri'])
            assert r['cost_hash']==file_hash(ROOT/'configs/system/cost_model.json')
            assert r['budget_sim_seconds']==9.836224400345905
            if r['status']!='complete':failures.append(r);continue
            s=load_json(folder/'summary.json');c=load_json(folder/'configuration.json')
            assert c['method']==json.loads(source_config)
            logs=[json.loads(x) for x in (folder/'rounds.jsonl').read_text().splitlines()]
            assert c['code_commit']==commit
            assert len(logs)==r['completed_rounds']==s['completed_rounds']
            assert s['training_steps']==len(logs)*24
            assert all(len(x['selected_clients'])==len(set(x['selected_clients']))==6 and x['sim_seconds_used']<=r['budget_sim_seconds'] for x in logs)
            if r['fidelity']=='full':assert s['stop_reason']=='simulated_budget'
            else:assert r['completed_rounds']==row['max_rounds']
            checked.append({'run_id':rid,'code_commit':commit,'protocol_hash':r['protocol_hash'],'commit_precedes_run':True,
                            'config_bytes_match':matches[0],'hash_budget_steps_valid':True})
    assert not git('diff','d24760b','--name-only','--','agents/ghj','shared/CHAMPION_DEV.json','shared/CHAMPION_FINAL.json','data/manifests','configs/system','pyproject.toml','uv.lock').strip()
    doc=file_hash(ROOT/'docs/course-requirements.md')
    assert doc=='3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c'
    write_json(ROOT/'agents/zzr/evidence/continuation-audit.json',{'completed_verified':len(checked),'checks':checked,'incomplete_registered':incomplete,'failed_records':failures,
       'ghj_history_champions_data_cost_file_environment_unchanged':True,'user_document_sha256':doc,'confirmation_runs':0,'test_runs':0,'peak_memory_bytes':None})
    print('Verified:',len(checked),'Incomplete:',len(incomplete),'Failures:',len(failures))
