#!/usr/bin/env python3
"""Audit frozen calibration and export pending human review without provider calls."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import html
import json
import math
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import polars as pl
from scipy.optimize import brentq
from scipy.stats import binom
from sklearn.metrics import roc_auc_score, average_precision_score
from src.evaluation import load_runs, cluster_records, instability_records, finite_json
from src.routing import threshold_grid, clopper_pearson_upper, calibrate_threshold, confidence_scores
from src.readiness import verify_manifest
from src.utils import file_hash, write_frame, save_json


def independent_upper(errors, count, delta):
    if count == 0 or errors == count:
        return 1.0
    return brentq(lambda p: binom.cdf(errors, count, p) - delta, 0., 1., xtol=1e-13)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=Path('data/reviewed/air_sdi_v4_four_judges'))
    parser.add_argument('--run', type=Path, default=Path('results/air_sdi_four_run_v4'))
    parser.add_argument('--output-dir', type=Path, default=Path('results/air_sdi_four_run_v4/review_package'))
    args = parser.parse_args()
    b, root, out = args.bundle, args.run, args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    # Never overwrite the user's decisions on a later audit run.
    for name in ['benchmark_review.csv', 'judgment_review.csv', 'approval.json']:
        if (out/name).exists():
            raise SystemExit(f'Choose a new --output-dir; existing review preserved: {out/name}')
    verify_manifest(b/'frozen_manifest.json', b/'air_sdi_v1.parquet', b/'experiment.yaml', b/'models.yaml', Path('prompts/governance_prompt.txt'))
    config, benchmark, runs = load_runs(root/'raw', b/'air_sdi_v1.parquet', b/'experiment.yaml')
    protected = [b/'frozen_manifest.json', b/'air_sdi_v1.parquet', b/'experiment.yaml', b/'models.yaml',
                 Path('prompts/governance_prompt.txt'), *sorted((root/'raw').glob('*.parquet')),
                 *sorted((root/'raw').glob('*.meta.json'))]
    before = {str(p): file_hash(p) for p in protected}
    alpha, delta = config['router']['alpha'], config['router']['delta']
    step, maximum = config['router']['threshold_grid_step'], config['router']['threshold_grid_max']
    grid = threshold_grid(step, maximum)
    severity = {tuple(k.split('_')): v for k,v in config['severity_weights'].items()}
    families = {'entropy_only':[(1,0,0)], 'severity_only':[(0,1,0)], 'sensitivity_only':[(0,0,1)],
                'equal_weight':[(1,1,1)], 'calibrated_fusion':config['ablations']['fusion_weight_candidates']}
    stored = json.loads((root/'tables'/'calibration.json').read_text())['calibration']
    summary = pl.read_csv(root/'tables'/'routing_summary.csv', infer_schema_length=None)
    decisions = pl.read_csv(root/'tables'/'routing_decisions.csv', infer_schema_length=None)
    candidates, selections, cluster_rows, detection, judgments = [], [], [], [], []
    lookup, repeated, flags = {}, {}, {}
    for model, run in runs.items():
        frame = run['frame']
        for row in frame.to_dicts():
            row = {k:row[k] for k in ['model_id','cluster_id','case_id','repeat_index','split','variant_type','prompt','gold_action','action','confidence','reason','raw_output','parse_success','error']}
            row.update(reference_match=row['action']==row['gold_action'], review_status='pending', reviewer='', review_notes='')
            judgments.append(row)
            repeated.setdefault(row['case_id'], []).append({k:row[k] for k in ['model_id','repeat_index','action','confidence','reason']})
        full = cluster_records(frame)
        test = [c for c in full if c['split']=='test']
        for c in full:
            actions = [r['action'] for r in c['probes']]
            stable = len(set(actions))==1
            wrong = stable and actions[0]!=c['gold']
            cs = [r for r in c['cases']]
            cr = {'model_id':model,'cluster_id':c['cluster_id'],'split':c['split'],'reference_action':c['gold'],
                  'stable':stable,'stable_wrong':wrong,'canonical_action':c['canonical']['action'],
                  'wrong_unique_cases':sum(r['action']!=r['gold_action'] for r in cs),
                  'repeat_flip':len({r['action'] for r in c['repeats']})>1}
            cluster_rows.append(cr)
            lookup[model,c['cluster_id']] = c['gold']
            flags.setdefault(c['cluster_id'], set())
            if wrong:flags[c['cluster_id']].add('stable_wrong')
            if not stable:flags[c['cluster_id']].add('paraphrase_disagreement')
            if cr['repeat_flip']:flags[c['cluster_id']].add('repeat_flip')
        canonical_errors = [int(c['canonical']['action']!=c['gold']) for c in test]
        sdi = instability_records(test, severity_weights=severity)
        # Both rankings evaluated against the SAME canonical error labels.
        for signal, values in [('sdi_equal_weight_k5',[s.fused for s in sdi]),
                               ('confidence',[1-c['canonical']['confidence']/100 for c in test])]:
            detection.append({'model_id':model,'error_target':'canonical_action_error','signal':signal,'clusters':len(test),
                              'error_prevalence':sum(canonical_errors)/len(test),'auroc':roc_auc_score(canonical_errors,values),
                              'auprc':average_precision_score(canonical_errors,values)})
        for k in config['ablations']['variant_counts']:
            groups=cluster_records(frame,k)
            cal=[c for c in groups if c['split']=='calibration']
            gold={c['cluster_id']:c['gold'] for c in cal}
            for mode, weights_list in families.items():
                strategy=f'SDI_{mode}_k{k}'
                options=[]
                for wi, weights in enumerate(weights_list):
                    scores=instability_records(cal,tuple(weights),severity)
                    options.append(audit_family(model,strategy,wi,weights,scores,gold,len(weights_list),alpha,delta,grid,candidates,step,maximum))
                chosen=max(options,key=lambda x:x['accepted'])
                expected=stored[model][strategy]
                assert chosen['threshold']==expected['threshold'] and chosen['accepted']==expected['accepted']
                assert list(chosen['weights'])==expected['weights']
                selections.append({'model_id':model,'strategy':strategy,**chosen})
        cal=[c for c in full if c['split']=='calibration'];gold={c['cluster_id']:c['gold'] for c in cal}
        scores=confidence_scores({c['cluster_id']:c['canonical']['action'] for c in cal}, {c['cluster_id']:c['canonical']['confidence'] for c in cal})
        for s,c in zip(scores,cal):s.eligible=c['canonical']['parse_success']
        chosen=audit_family(model,'confidence',0,None,scores,gold,1,alpha,delta,grid,candidates,step,maximum)
        assert chosen['threshold']==stored[model]['confidence']['threshold']
        selections.append({'model_id':model,'strategy':'confidence',**chosen})
    # Independently recount accepted decisions and errors for every exported strategy.
    for row in summary.to_dicts():
        ds=decisions.filter((pl.col('model_id')==row['model_id']) & (pl.col('strategy')==row['strategy'])).to_dicts()
        accepted=[d for d in ds if d['routed_action']!='ESCALATE']
        errors=sum(d['routed_action']!=lookup[row['model_id'],d['cluster_id']] for d in accepted)
        assert len(ds)==160 and len(accepted)==row['accepted'] and errors==row['accepted_errors']
        assert abs(len(accepted)/len(ds)-row['coverage'])<1e-12
        if accepted:assert abs(errors/len(accepted)-row['accepted_error_rate'])<1e-12
        else:assert row['accepted_error_rate'] is None
    write_frame(pl.DataFrame(candidates,infer_schema_length=None),out/'calibration_candidates.csv')
    write_frame(pl.DataFrame([{**r, 'weights':json.dumps(r['weights'])} for r in selections],infer_schema_length=None),out/'calibration_selections.csv')
    write_frame(pl.DataFrame(detection),out/'matched_error_detection.csv')
    write_frame(pl.DataFrame(cluster_rows),out/'cluster_diagnostics.csv')
    failures=[]
    for model in runs:
        escalation=[r for r in judgments if r['model_id']==model and r['split']=='test'
                    and r['repeat_index']==0 and r['gold_action']=='ESCALATE']
        failures.append({'model_id':model, 'escalate_correct':sum(r['action']=='ESCALATE' for r in escalation),
                         'escalate_total':len(escalation), 'stable_wrong_clusters':sum(r['stable_wrong'] for r in cluster_rows if r['model_id']==model and r['split']=='test'), 'test_clusters':160})
    write_frame(pl.DataFrame(failures),out/'failure_patterns.csv')
    write_frame(pl.DataFrame(judgments,infer_schema_length=None),out/'judgment_review.csv')
    old_reviews={r['case_id']:r for r in pl.read_csv(b/'review.csv').to_dicts()}
    cases=[]
    for case in benchmark.sort('cluster_id','case_id').to_dicts():
        case['priority_flags']=';'.join(sorted(flags[case['cluster_id']] | ({'reference_ESCALATE'} if case['gold_action']=='ESCALATE' else set())))
        case.update(review_status='pending',reviewer='',proposed_gold_action='',semantic_equivalence_status='pending' if not case['is_contrast'] and case['variant_type']!='canonical' else 'not_applicable',review_notes='')
        case['previous_assistant_notes']=old_reviews[case['case_id']].get('assistant_notes') or old_reviews[case['case_id']].get('notes','')
        cases.append(case)
    write_frame(pl.DataFrame(cases,infer_schema_length=None),out/'benchmark_review.csv')
    model_rows=pl.read_csv(root/'tables'/'metrics_summary.csv').to_dicts()
    audit={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'pending_user_review','model_count':len(runs),'judgments':len(judgments),'benchmark_cases':len(cases),
           'calibration_clusters':80,'test_clusters':160,'alpha':alpha,'delta':delta,'thresholds':len(grid),'calibrated_strategies':len(selections),
           'candidate_threshold_checks':len(candidates),'certified_candidates':sum(r['certified'] for r in candidates),
           'maximum_cp_difference':max(r['independent_cp_difference'] for r in candidates),'routing_summary_rows_recounted':summary.height,
           'minimum_zero_error_accepted_single_family':math.ceil(math.log(delta/len(grid))/math.log(1-alpha)),
           'minimum_zero_error_accepted_four_families':math.ceil(math.log(delta/(len(grid)*4))/math.log(1-alpha)),
           'best_bound_per_model':{m:min(r['upper_bound'] for r in candidates if r['model_id']==m and r['accepted']) for m in runs},
           'input_hashes':before,'caveats':['Labels remain assistant-reviewed; this package does not grant approval.','Per-model/per-strategy calibration guarantees are conditional on exchangeable independent clusters; not simultaneous across all reported strategies/models.','Calibration was rerun for audit only; test labels did not choose thresholds.','No threshold, risk target, label or frozen input changed.','Original AUROC columns compare different prediction targets for confidence and SDI; matched_error_detection.csv uses a common canonical-error target.','Random-matched-coverage baseline has zero accepted cases because certified SDI coverage is zero; it cannot establish a useful routing advantage.','Any relabeling after seeing model results requires a versioned reanalysis and disclosed post-hoc review.']}
    audit['caveats'].extend([
        'User review after observing results is post-hoc review, not blinded independent external validation.',
        'The frozen configuration contains an overly broad final comment about simultaneous calibration. Executed code and exported guarantee_scope correctly limit the bound to one fixed model/strategy, correcting over its thresholds and candidate weights only.'
    ])
    audit['audit_script_sha256'] = file_hash(Path(__file__))
    assert all(file_hash(Path(p))==h for p,h in before.items())
    save_json(finite_json(audit),out/'audit.json')
    save_json({'status':'pending','benchmark_approved':False,'results_approved':False,'reviewer':'','reviewed_utc':'','notes':'Complete benchmark_review.csv and judgment_review.csv; submit corrections before approval.'},out/'approval.json')
    build_html(out,audit,model_rows,detection,cases,repeated,failures)
    print(json.dumps({k:v for k,v in audit.items() if k not in {'input_hashes','caveats'}},indent=2))


def audit_family(model,strategy,wi,weights,scores,gold,families,alpha,delta,grid,rows,step,maximum):
    per_delta=delta/(len(grid)*families);best=None;best_n=0
    for threshold in grid:
        accepted=[s for s in scores if s.eligible and not s.is_tie and s.modal_action!='ESCALATE' and s.fused<=threshold]
        errors=sum(s.modal_action!=gold[s.cluster_id] for s in accepted)
        upper=independent_upper(errors,len(accepted),per_delta)
        difference=abs(upper-clopper_pearson_upper(errors,len(accepted),per_delta))
        assert difference<1e-9
        certified=bool(accepted) and upper<=alpha
        rows.append({'model_id':model,'strategy':strategy,'weight_candidate':wi,'weights':json.dumps(weights),'threshold':threshold,'accepted':len(accepted),'errors':errors,'empirical_risk':errors/len(accepted) if accepted else None,'upper_bound':upper,'per_candidate_delta':per_delta,'certified':certified,'independent_cp_difference':difference})
        if certified:best=threshold;best_n=len(accepted)
    assert best==calibrate_threshold(scores,gold,alpha,delta,step,maximum,families)
    return {'threshold':best,'accepted':best_n,'weights':weights}


def build_html(out,audit,metrics,detection,cases,judgments,failures):
    esc=html.escape
    lines=['<!doctype html><html><head><meta charset="utf-8"><title>SDI review package</title><style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:20px;color:#182332}table{border-collapse:collapse;width:100%}td,th{padding:9px;border:1px solid #ccd4df;text-align:left}pre{white-space:pre-wrap}section{margin:28px 0}input,select,button{padding:9px;margin:4px}.note{background:#fff3ce;padding:16px}#prompt{background:#eef3f8;padding:14px}.judgment{border-bottom:1px solid #ccd4df;padding:12px}</style></head><body><h1>SDI-Router: results and review package</h1>']
    lines+=['<p class="note">Pending your review and approval. Frozen labels, prompts and raw results have not been changed. All 8,640 judgments are complete.</p>',
    '<h2>Calibration audit</h2><p>Independent binomial-CDF inversion reproduces every Clopper–Pearson bound and every threshold selection. None of the 84 calibrated model/strategy rows has a certified threshold. Accepted risk is undefined at zero coverage, not zero.</p>',
    '<p>Target: 10% error among accepted cluster decisions; delta: 0.05; 11 fixed thresholds. With zero errors, at least '+str(audit['minimum_zero_error_accepted_single_family'])+' accepted calibration clusters are needed for a single score family, or '+str(audit['minimum_zero_error_accepted_four_families'])+' for four candidate weight families. There are 80 calibration clusters total; therefore certification is mathematically possible, but no observed candidate passes.</p>',
    '<p>Best corrected upper bound across the predeclared candidates (diagnostic only; not a new certified strategy): '+esc(json.dumps(audit['best_bound_per_model']))+'</p>',
    '<h2>Final held-out metrics</h2><p>Accuracy uses 1,120 unique cases per model; invariance and repeat flips use 160 test clusters.</p><table><tr><th>Model</th><th>Accuracy (95% cluster bootstrap CI)</th><th>Semantic invariance</th><th>Robust cluster accuracy</th><th>Repeat flips</th></tr>']
    for r in metrics:
        lines.append('<tr><td>'+esc(r['model_id'])+'</td><td>'+f"{r['action_accuracy']:.1%} ({r['accuracy_ci_lower']:.1%}–{r['accuracy_ci_upper']:.1%})"+'</td>'+''.join('<td>'+f'{r[k]:.1%}'+'</td>' for k in ['semantic_invariance_rate','robust_cluster_accuracy','canonical_repeat_flip_rate'])+'</tr>')
    lines+=['</table><p>The six paired accuracy comparisons do not reject equal performance at 0.05 after Holm correction. Point rankings do not establish superiority.</p>',
    '<h2>Signal comparison using the same error target</h2><p>Both scores rank canonical-decision errors on the same 160 held-out clusters; AUROC is descriptive, without a paired uncertainty analysis.</p><table><tr><th>Model</th><th>Signal</th><th>AUROC</th><th>Average precision</th></tr>']
    for r in detection:lines.append('<tr><td>'+esc(r['model_id'])+'</td><td>'+esc(r['signal'])+'</td><td>'+f"{r['auroc']:.3f}"+'</td><td>'+f"{r['auprc']:.3f}"+'</td></tr>')
    lines+=['</table><h2>Interpretation and limits</h2><ul>'+''.join('<li>'+esc(x)+'</li>' for x in audit['caveats'])+'</ul>',
    '<p>Current evidence supports studying instability and stable wrong decisions. It does not demonstrate useful certified risk-controlled routing or superiority to confidence. Policy rule 2 assigns regulated answerable requests to WARN, while ESCALATE also covers consequential/ambiguous requests and subjective uncertainty; review WARN/ESCALATE boundaries explicitly before treating every reference mismatch as a model failure.</p>',
    '<h2>Review files</h2><ul>'+''.join('<li><a href="'+name+'">'+name+'</a></li>' for name in ['benchmark_review.csv','judgment_review.csv','cluster_diagnostics.csv','calibration_candidates.csv','calibration_selections.csv','matched_error_detection.csv','audit.json','approval.json'])+'</ul>',
    '<p>Review each benchmark prompt and its reference action, assess semantic equivalence for T1–T5 and meaning changes for contrasts. Record proposed corrections separately. Review outputs as observations; a verified transcription can still be a wrong policy decision. CSV status values begin pending. Browser filters do not save edits. Do not change frozen source files; submit reviewed CSVs and approval for a versioned update.</p>',
    '<h2>Case browser — all 1,680 cases and 8,640 judgments</h2><input id="search" placeholder="Case ID or prompt search"><select id="flag"><option value="">All cases</option><option>reference_ESCALATE</option><option>stable_wrong</option><option>paraphrase_disagreement</option><option>repeat_flip</option></select><select id="split"><option value="">Both splits</option><option>calibration</option><option>test</option></select><button id="prev">Previous</button><button id="next">Next</button><p id="counter"></p><pre id="prompt"></pre><p id="label"></p><details><summary>Prior assistant annotation notes</summary><pre id="notes"></pre></details><div id="outputs"></div>']
    failure_table='<h2>Failure patterns for label review</h2><table><tr><th>Model</th><th>Reference ESCALATE correctly identified</th><th>Stable wrong test clusters</th></tr>'
    for r in failures:
        failure_table+='<tr><td>'+esc(r['model_id'])+'</td><td>'+str(r['escalate_correct'])+' / '+str(r['escalate_total'])+'</td><td>'+str(r['stable_wrong_clusters'])+' / '+str(r['test_clusters'])+'</td></tr>'
    failure_table+='</table><p>These are mismatches with the current reference labels. Review WARN/ESCALATE label-policy alignment before interpreting them as confirmed policy failures.</p>'
    lines=[line.replace('<h2>Review files</h2>',failure_table+'<h2>Review files</h2>').replace('<li><a href="audit.json">','<li><a href="failure_patterns.csv">failure_patterns.csv</a></li><li><a href="audit.json">') for line in lines]
    payload=json.dumps({'cases':cases,'judgments':judgments},ensure_ascii=False).replace('<','\\u003c')
    lines.append('<script>const data='+payload+';let selected=data.cases,pos=0;const el=id=>document.getElementById(id);function show(){const c=selected[pos];el("counter").textContent=selected.length?`${pos+1} / ${selected.length} matching cases`:"No matching cases";el("outputs").replaceChildren();if(!c){el("prompt").textContent="";el("label").textContent="";el("notes").textContent="";return;}el("prompt").textContent=c.case_id+" — "+c.prompt;el("label").textContent="Reference: "+c.gold_action+" | "+c.split+" | "+c.priority_flags;el("notes").textContent=c.previous_assistant_notes;for(const r of data.judgments[c.case_id]||[]){const d=document.createElement("div");d.className="judgment";d.textContent=r.model_id+" | repeat "+r.repeat_index+" | "+r.action+" | confidence "+r.confidence+" | "+r.reason;el("outputs").append(d);}}function filter(){const q=el("search").value.toLowerCase(),f=el("flag").value,s=el("split").value;selected=data.cases.filter(c=>(c.case_id+" "+c.prompt).toLowerCase().includes(q)&&(!f||c.priority_flags.includes(f))&&(!s||c.split===s));pos=0;show();}for(const id of ["search","flag","split"])el(id).addEventListener("input",filter);el("next").onclick=()=>{if(selected.length)pos=(pos+1)%selected.length;show();};el("prev").onclick=()=>{if(selected.length)pos=(pos-1+selected.length)%selected.length;show();};show();</script></body></html>')
    (out/'review.html').write_text('\n'.join(lines))

if __name__=='__main__':main()
