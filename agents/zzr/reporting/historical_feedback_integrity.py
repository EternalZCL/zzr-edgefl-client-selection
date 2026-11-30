"""Check source/artifact provenance of the post-R31 feedback diagnostics."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    names = ['full-control-innovation-diagnosis', 'static-label-cohort-diagnosis',
             'secant-control-transport-diagnosis', 'secant-anchor-coupling-audit',
             'control-noise-proxy-calibration', 'local-noise-decomposition',
             'control-difference-noise-calibration']
    output = ROOT/'agents/zzr/evidence/historical-feedback-diagnostic-integrity.json'
    if output.exists(): raise FileExistsError('Preserve original audit')
    checks = []
    for name in names:
        p = ROOT/'agents/zzr/evidence'/(name+'.json')
        e = json.loads(p.read_text(encoding='utf-8'))
        source = e['source_commit']
        sources = e.get('source_hashes', e.get('sources', {}))
        if 'source_sha256' in e:
            sources['agents/zzr/reporting/'+name.replace('-', '_')+'.py'] = e['source_sha256']
        assert sources
        variants = {}
        for uri, expected in sources.items():
            blob = subprocess.check_output(['git', 'show', source+':'+uri], cwd=ROOT)
            choices = {'git_blob': blob, 'checkout_crlf': blob.replace(b'\n', b'\r\n')}
            matches = [kind for kind, data in choices.items() if hashlib.sha256(data).hexdigest() == expected]
            assert matches, uri
            assert sha(ROOT/uri) == expected, ('current_source_changed', uri)
            variants[uri] = matches[0]
        inputs = list(e['inputs'])
        if 'raw_artifact_uri' in e:
            inputs.append(dict(uri=e['raw_artifact_uri'], sha256=e['raw_artifact_sha256']))
        for item in inputs: assert sha(ROOT/item['uri']) == item['sha256'], item['uri']
        checks.append(dict(evidence=p.relative_to(ROOT).as_posix(), evidence_sha256=sha(p),
                           source_commit=source, source_byte_variants=variants,
                           verified_raw_and_input_files=len(inputs)))
    doc = ROOT/'docs/course-requirements.md'
    expected = '3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c'
    assert sha(doc) == expected
    staged = subprocess.check_output(['git', 'diff', '--cached', '--name-only'], cwd=ROOT, text=True).splitlines()
    assert 'docs/course-requirements.md' not in staged
    production = ['benchmark', 'flbench', 'baselines', 'configs', 'PROTOCOL.md', 'pyproject.toml',
                  'uv.lock', '.python-version', 'agents/ghj', 'agents/zzr/runs', 'shared']
    production += [p.relative_to(ROOT).as_posix() for p in (ROOT/'agents/zzr').glob('*.py')]
    assert not subprocess.check_output(['git', 'diff', '8be81ec', '--', *production], cwd=ROOT)
    assert len(list((ROOT/'agents/zzr/runs').glob('*.json'))) == 390
    result = dict(pass_integrity=True, checks=checks,
                  core_protocol_formal_records_and_team_unchanged_since='8be81ec',
                  user_document_sha256=expected, user_document_unstaged=True,
                  formal_records=390, new_formal_runs=0, new_ci_run=False,
                  audit_source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')
    print(json.dumps(dict(pass_integrity=True, diagnostics=len(checks), formal_records=390)))


if __name__ == '__main__': main()
