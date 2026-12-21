from __future__ import annotations
import hashlib,json,platform,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path('/opt/kaldi-runs/l2-module/nvidia/kernel')
AUDIT=Path('/opt/kaldi-runs/l2-module/h20-l2-audit-20260911')
RUNS=[]
for p in sorted(ROOT.glob('l2-plan-20260911-*')):
    if p.name == 'l2-plan-20260911-cuda_decoder':
        # Superseded by the v2 run after the decoder throughput unit was
        # corrected from the generic GElems/s fallback to arcs/s.
        continue
    if (p/'l2-summary.json').exists() and (p/'l2-detailed-results.json').exists():
        RUNS.append(p)
AUDIT.mkdir(parents=True,exist_ok=True)
raw=[]
summaries=[]
for run in RUNS:
    s=json.loads((run/'l2-summary.json').read_text())
    summaries.append({'run_id':run.name,'path':str(run),'summary':s})
    for r in json.loads((run/'l2-detailed-results.json').read_text()):
        r=dict(r); r['source_run']=run.name; raw.append(r)

def cmd(*args):
    try:return subprocess.run(args,capture_output=True,text=True,check=False).stdout.strip()
    except Exception:return ''

env={
 'generated_at':datetime.now(timezone.utc).astimezone().isoformat(),
 'platform':'nvidia','hardware':cmd('nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader,nounits'),
 'cuda_visible_devices':cmd('bash','-lc','echo ${CUDA_VISIBLE_DEVICES:-all}'),
 'python':sys.version,'python_executable':sys.executable,
 'torch_version':cmd(sys.executable,'-c','import torch; print(torch.__version__)'),
 'torch_cuda_runtime':cmd(sys.executable,'-c','import torch; print(torch.version.cuda)'),
 'triton_version':cmd(sys.executable,'-c','import triton; print(getattr(triton,"__version__","unknown"))'),
 'nsys_version':cmd('nsys','--version'),'git_commit':cmd('git','rev-parse','HEAD'),
 'git_status':cmd('git','status','--short'),
}
(AUDIT/'environment.json').write_text(json.dumps(env,ensure_ascii=False,indent=2)+'\n')
(AUDIT/'run-references.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2)+'\n')
(AUDIT/'detailed-results.json').write_text(json.dumps(raw,ensure_ascii=False,indent=2)+'\n')
comp=[r for r in raw if r.get('status')=='passed' and r.get('comparison_status')=='COMPARABLE' and r.get('t_c_ratio') is not None]
(AUDIT/'comparable-subset.json').write_text(json.dumps(comp,ensure_ascii=False,indent=2)+'\n')
blockers=[]
for r in raw:
    # SKIPPED_NOT_COMPARABLE is an explicit coverage gap, not a failed
    # workload.  Keep it in blockers/follow-up so the missing native CUDA
    # adapter is visible without counting the diagnostic Triton run as PASS.
    if r.get('comparison_status') in {'NOT_COMPARABLE', 'SKIPPED_NOT_COMPARABLE'} or r.get('status')!='passed':
        blockers.append({'module':r.get('module'),'workload':r.get('workload'),'status':r.get('status'),'comparison_status':r.get('comparison_status'),'reason':r.get('reason')})
(AUDIT/'blockers.json').write_text(json.dumps(blockers,ensure_ascii=False,indent=2)+'\n')
limitations=[
    {
        'module':'batched_cmvn',
        'workload':'fused spectral+CMVN+i-vector composition',
        'reason':'The current batched CMVN adapter exposes a stage-level apply_cmvn ABI. Its synthetic 10000-frame e2e composition does not pass the CUDA/Triton correctness gate, so this audit reports the native batched CMVN stage and does not claim a fused pipeline measurement.'
    },
    {
        'module':'cuda_decoder',
        'workload':'AdvanceDecoding/GetBestPath',
        'reason':'The current adapter provides Triton state-layout kernels only; native CudaDecoder integration is required for a fair CUDA latency denominator.'
    },
]
(AUDIT/'limitations.json').write_text(json.dumps(limitations,ensure_ascii=False,indent=2)+'\n')
prof=[]
for run in RUNS:
    p=run/'profiler'/'profiler.json'
    if p.exists(): prof.append({'run_id':run.name,'profiler':json.loads(p.read_text())})
(AUDIT/'profiler-coverage.json').write_text(json.dumps(prof,ensure_ascii=False,indent=2)+'\n')
status='PROFILED' if all(s['summary'].get('status') in {'profiled','passed'} for s in summaries) else 'INCOMPLETE'
summary={'schema_version':'1.0','kind':'l2-module-audit','level':'L2','protocol':'performance-test-plan.md §5','generated_at':datetime.now(timezone.utc).astimezone().isoformat(),'status':status,'run_count':len(RUNS),'workload_count':len(raw),'passed_count':sum(r.get('status')=='passed' for r in raw),'failed_count':sum(r.get('status')=='failed' for r in raw),'skipped_count':sum(r.get('status')=='skipped' for r in raw),'comparable_count':len(comp),'not_comparable_count':sum(r.get('comparison_status') in {'NOT_COMPARABLE','SKIPPED_NOT_COMPARABLE'} for r in raw),'skipped_not_comparable_count':sum(r.get('comparison_status')=='SKIPPED_NOT_COMPARABLE' for r in raw),'runs':[r.name for r in RUNS],'environment':'environment.json','detailed_results':'detailed-results.json','comparable_subset':'comparable-subset.json','profiler_coverage':'profiler-coverage.json','blockers':'blockers.json','limitations':'limitations.json','threshold_policy':'No formal PASS/WARN/FAIL thresholds applied; first-run evidence is PROFILED.'}
(AUDIT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')

def f(v):
    if v is None:return '-'
    return f'{v:.6g}' if isinstance(v,float) else str(v)
lines=['# H20 L2 Module Throughput / Latency Audit','',f'- Status: **{status}**', '- Protocol: `performance-test-plan.md §5`', '- Backend comparison: native CUDA vs Triton where the direct adapter exposes a fair CUDA denominator.', '- Samples: all L2 workloads, including decoder API flows, use 5 warmup + 20 repeats.', '- Latency samples are CUDA-event device times; profiler traces are collected in a separate pass and are not mixed into the latency statistics.', '- Direct decoder kernels without a native CUDA denominator are archived as `SKIPPED_NOT_COMPARABLE`; their Triton timings remain diagnostic only.', '', '## Coverage','', '| Module | Workloads | Passed | Failed | SKIPPED_NOT_COMPARABLE |', '|---|---:|---:|---:|---:|']
for run in summaries:
    run_records=[r for r in raw if r.get('source_run')==run['run_id']]
    lines.append(
        f"| {', '.join(sorted({str(r.get('module','-')) for r in run_records}))} | "
        f"{len(run_records)} | {sum(r.get('status')=='passed' for r in run_records)} | "
        f"{sum(r.get('status')=='failed' for r in run_records)} | "
        f"{sum(r.get('comparison_status')=='SKIPPED_NOT_COMPARABLE' for r in run_records)} |"
    )
lines += ['', '## Detailed module-level results','', '| Module | Workload | Unit | CUDA throughput | Triton throughput | CUDA P50/P95/P99 ms | Triton P50/P95/P99 ms | T/C | Status |', '|---|---|---|---:|---:|---|---|---:|---|']
for r in raw:
    cl=r.get('cuda_latency',{}) or {}; tl=r.get('triton_latency',{}) or {}
    clat='/'.join(f(cl.get(k)) for k in ('p50_ms','p95_ms','p99_ms')); tlat='/'.join(f(tl.get(k)) for k in ('p50_ms','p95_ms','p99_ms'))
    lines.append(f"| {r.get('module')} | {r.get('workload')} | {r.get('throughput_unit','-')} | {f(r.get('cuda_throughput'))} | {f(r.get('triton_throughput'))} | {clat} | {tlat} | {f(r.get('t_c_ratio'))} | {r.get('comparison_status','-')}/{r.get('status')} |")
lines += ['', '## Required decoder metrics', '', '- Native C++ API adapter workloads are `AdvanceDecoding_sequence`, `GetBestPath_after_AdvanceDecoding`, and `FullDecoderFlow` (primary). CUDA/Triton share fixture, state reset, timing synchronization, and checksum validation.', '- `expand_arcs` remains direct-kernel evidence; API rows are comparable only when input and best-path checksums agree.', '', '## Blockers / follow-up', '']
if blockers:
    for b in blockers: lines.append(f"- `{b['module']}::{b['workload']}` — {b['comparison_status']}: {b['reason']}")
else: lines.append('- None.')
lines += ['', '## Known protocol limitations', '']
for item in limitations:
    lines.append(f"- `{item['module']}::{item['workload']}` — {item['reason']}")
lines += ['', '## Reproducibility / archive', '', '- Raw detailed records: `detailed-results.json` and each per-run `l2-detailed-results.json`.', '- Nsight `.nsys-rep`, `.sqlite`, kernel summary CSV, command logs and hashes are under each run `profiler/` directory.', '- Each run has `SHA256SUMS`; this audit directory is also frozen with `SHA256SUMS` after generation.', '- Formal threshold evaluation is intentionally deferred; this is a first-run `PROFILED` baseline.']
(AUDIT/'final-report.md').write_text('\n'.join(lines)+'\n')
files=[]
for p in sorted(AUDIT.rglob('*')):
    if p.is_file() and p.name!='SHA256SUMS': files.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(AUDIT)}")
(AUDIT/'SHA256SUMS').write_text('\n'.join(files)+'\n')
print(json.dumps(summary,ensure_ascii=False,indent=2))
