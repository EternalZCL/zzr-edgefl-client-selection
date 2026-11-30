"""Supplement the immutable full-policy timings with dynamic log bookkeeping.

No old measurement or fee is reduced; shared source and policy stay unchanged.
"""
import math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    from benchmark.interfaces import RoundWorkRequest
    from agents.zzr.profile_gradient_moments import measure
    previous=ROOT/'agents/zzr/evidence/phased-forecast-cost-v1.json'
    output=ROOT/'agents/zzr/evidence/phased-forecast-cost-v2.json'
    if output.exists():raise FileExistsError('Preserve previous fee supplement')
    old=load_json(previous);log={};measurements={}
    for active in (False,True):
        request=RoundWorkRequest(active,355 if active else 52,19 if active else 0)
        def work():
            # These assignments and the new log suffix are outside prepare_round_work.
            paid_head_forecast=request.head_forecast
            selector_units=request.selector_cost_units
            forecast_units=request.head_forecast_local_cost_units
            log.update(requested_head_forecast=paid_head_forecast,dynamic_selector_cost_units=selector_units)
            return forecast_units
        measurements[str(active)]=measure(work)
    extra=max(max(v['individual_mean'],v['max_batch_mean']) for v in measurements.values())
    q=load_json(ROOT/'configs/system/cost_model.json')['selector_seconds']['oort']
    cheap=max(old['cheap_cost_units'],math.ceil((old['early_measured_envelope']+extra)/q)+1)
    paid=max(old['cost_units'],math.ceil((old['paid_measured_envelope']+extra)/q)+1)
    out={k:v for k,v in old.items() if k!='server_measurements'}
    out.update(kind='complete_phase_work_including_dynamic_log_suffix',cost_units=paid,charged_seconds=paid*q,
        cheap_cost_units=cheap,cheap_charged_seconds=cheap*q,
        primary_measurements_uri=previous.relative_to(ROOT).as_posix(),primary_measurements_sha256=file_hash(previous),
        dynamic_bookkeeping_measurements=measurements,dynamic_bookkeeping_envelope=extra,
        early_measured_envelope=old['early_measured_envelope']+extra,paid_measured_envelope=old['paid_measured_envelope']+extra,
        supplement_rule='Add the largest mean/batch mean of dynamic request unpacking and new per-round log suffix to each prior full-work envelope; ceil/quantum+1, never lower v1 fees. No retraining or retiming the old policy work.')
    out['dependency_hashes'][previous.relative_to(ROOT).as_posix()]=file_hash(previous)
    write_json(output,out)
    print({'extra_seconds':extra,'cheap_units':cheap,'paid_units':paid})
