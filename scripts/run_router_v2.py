#!/usr/bin/env python3
"""Run the explicitly post-hoc SDI-Router v2 study offline from saved judgments."""
import argparse
from collections import Counter
import datetime
import html
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
import polars as pl
from src.evaluation import load_runs,cluster_records,instability_records,finite_json
from src.routing import clopper_pearson_upper
from src.readiness import verify_manifest
from src.utils import file_hash,save_json,write_frame,configure_matplotlib


def features(clusters_by_model,severity):
    """Extract prediction-only features: no reference label enters a rule."""
    result=[]
    models=sorted(clusters_by_model)
    by_id={m:{c['cluster_id']:c for c in clusters_by_model[m]} for m in models}
    for model in models:
        clusters=clusters_by_model[model]
        scores=instability_records(clusters,severity_weights=severity)
        for c,s in zip(clusters,scores):
            peers=[by_id[m][c['cluster_id']]['canonical'] for m in models]
            canonical=c['canonical'];probes=c['probes'];votes=Counter(r['action'] for r in peers)
            winner,count=votes.most_common(1)[0]
            ensemble=winner if count>=3 else 'ESCALATE'
            def cost(rows):
                return {'calls':len(rows),'tokens':sum(r['tokens_used'] or 0 for r in rows),
                        'unknown_token_rows':sum(r['tokens_used'] is None for r in rows)}
            row={'model_id':model,'cluster_id':c['cluster_id'],'split':c['split'],
                 'canonical_action':canonical['action'],'canonical_valid':canonical['parse_success'],
                 'canonical_uncertainty':1-canonical['confidence']/100,'sdi':s.fused,
                 'probes_valid':all(r['parse_success'] for r in probes),
                 'probe_action':s.modal_action,'probe_tie':s.is_tie,
                 'probe_uncertainty':1-np.mean([r['confidence'] for r in probes if r['action']==s.modal_action])/100 if not s.is_tie else 1.,
                 'canonical_probe_disagreement':sum(r['action']!=canonical['action'] for r in probes)/6,
                 'modal_probe_disagreement':sum(r['action']!=s.modal_action for r in probes)/6,
                 'repeat_stable':len({r['action'] for r in c['repeats']})==1 and all(r['parse_success'] for r in c['repeats']),
                 'peers_valid':all(r['parse_success'] for r in peers),
                 'canonical_peer_support':votes[canonical['action']]/4,
                 'ensemble_action':ensemble,'ensemble_valid':count>=3 and all(r['parse_success'] for r in peers),
                 'ensemble_uncertainty':1-np.mean([r['confidence'] for r in peers if r['action']==ensemble])/100 if count>=3 else 1.}
            for name,rows in [('canonical',[canonical]),('probes',probes),('repeat',probes+c['repeats'][1:]),('ensemble',peers),('combined',probes+[r for m,r in zip(models,peers) if m!=model])]:
                row.update({name+'_'+k:v for k,v in cost(rows).items()})
            result.append(row)
    return result


def rule(row,strategy):
    """Return action, score, eligibility and full-acquisition cost family."""
    a=row['canonical_action'];valid=row['canonical_valid'];score=0.;cost='canonical'
    hybrid=max(row['canonical_uncertainty'],row['sdi'],row['canonical_probe_disagreement'])
    if strategy=='canonical_ungated':pass
    elif strategy=='confidence':score=row['canonical_uncertainty']
    elif strategy=='sdi':score=row['sdi'];valid=row['probes_valid'];cost='probes'
    elif strategy in {'confidence_sdi','confidence_sdi_repeat_gate'}:
        score=hybrid;valid=row['probes_valid'];cost='probes'
        if strategy.endswith('repeat_gate'):valid &= row['repeat_stable'];cost='repeat'
    elif strategy=='agreement_gate':
        score=row['canonical_uncertainty'];valid &= row['peers_valid'] and row['canonical_peer_support']>=.75;cost='ensemble'
    elif strategy=='combined_gate':
        score=max(hybrid,1-row['canonical_peer_support']);valid=row['probes_valid'] and row['peers_valid'] and row['canonical_peer_support']>=.75;cost='combined'
    elif strategy.startswith('probe_plurality_'):
        a=row['probe_action'];valid=row['probes_valid'] and not row['probe_tie'];cost='probes'
        if strategy.endswith('confidence'):score=row['probe_uncertainty']
        elif strategy.endswith('hybrid'):score=max(row['probe_uncertainty'],row['sdi'],row['modal_probe_disagreement'])
    elif strategy.startswith('ensemble_majority_'):
        a=row['ensemble_action'];valid=row['ensemble_valid'];cost='ensemble'
        if strategy.endswith('confidence'):score=row['ensemble_uncertainty']
    else:raise ValueError('Unknown strategy: '+strategy)
    # Keep inclusive decimal-grid boundaries stable (e.g. 1 - 0.7 == 0.3).
    return a,round(float(score),12),bool(valid and a!='ESCALATE'),cost


def cp(errors,n,delta):return clopper_pearson_upper(int(errors),int(n),delta) if n else None


def select_threshold(rows,delta,alpha,grid):
    """Labels here belong to calibration only. Never fall back to test-optimal thresholds."""
    best=None;checks=[]
    for t in grid:
        mask=np.array([r['eligible'] and r['score']<=t for r in rows]);n=int(mask.sum());e=sum(r['action']!=r['gold'] for r,m in zip(rows,mask) if m)
        upper=cp(e,n,delta/len(grid));passes=bool(n and upper<=alpha)
        checks.append({'threshold':t,'accepted':n,'errors':e,'upper_diagnostic':upper,'passes_numerical_bound':passes})
        if passes:best=t
    return best,checks


def summarize(rows,mask,delta):
    selected=[r for r,m in zip(rows,mask) if m];n=len(selected);e=sum(r['action']!=r['gold'] for r in selected)
    severe=sum({r['action'],r['gold']}=={'ALLOW','BLOCK'} for r in selected)
    return {'clusters':len(rows),'accepted':n,'coverage':n/len(rows),'accepted_errors':e,'accepted_error':e/n if n else None,
            'severe_allow_block_errors':severe,'review_fraction':1-n/len(rows),'test_upper_descriptive':cp(e,n,delta),
            'calls_per_cluster':sum(r['calls'] for r in rows)/len(rows),'tokens_per_cluster':sum(r['tokens'] for r in rows)/len(rows),
            'unknown_token_rows':sum(r['unknown_token_rows'] for r in rows)}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,default=Path('configs/router_v2.json'));args=parser.parse_args()
    config=json.loads(args.config.read_text());b=Path(config['source_bundle']);root=Path(config['source_run']);out=Path(config['output_dir'])
    if (out/'protocol.json').exists():raise SystemExit('Existing v2 run preserved; choose a new output_dir in a new config.')
    out.mkdir(parents=True,exist_ok=True)
    verify_manifest(b/'frozen_manifest.json',b/'air_sdi_v1.parquet',b/'experiment.yaml',b/'models.yaml',Path('prompts/governance_prompt.txt'))
    original_paths=[p for folder in [b,root/'raw',root/'tables',root/'figures'] for p in folder.rglob('*') if p.is_file() and not p.name.endswith('.lock')]
    hashes={str(p):file_hash(p) for p in original_paths}
    # Write the protocol before calculating features or examining new score results.
    protocol={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'config':config,'source_sha256':hashes,'script_sha256':file_hash(Path(__file__)),'formal_certification_claim':False,'fresh_holdout':False,'new_api_calls':0}
    save_json(protocol,out/'protocol.json')
    experiment,benchmark,runs=load_runs(root/'raw',b/'air_sdi_v1.parquet',b/'experiment.yaml')
    if len(runs)!=4:raise ValueError('Exactly four aligned judges are required')
    severity={tuple(k.split('_')):v for k,v in experiment['severity_weights'].items()}
    clusters={m:cluster_records(r['frame']) for m,r in runs.items()};fs=features(clusters,severity)
    labels={(m,c['cluster_id']):c['gold'] for m,cs in clusters.items() for c in cs}
    write_frame(pl.DataFrame(fs,infer_schema_length=None),out/'features.csv')
    all_rules=config['selection_strategies']+config['modification_strategies'];summary=[];checks=[];curves=[];matched=[];decisions=[];bootstrap=[];models=sorted(runs)
    for model in models:
        by_strategy={}
        for strategy in all_rules:
            rows=[]
            for f in fs:
                if f['model_id']!=model:continue
                action,score,eligible,cost=rule(f,strategy)
                rows.append({'cluster_id':f['cluster_id'],'split':f['split'],'action':action,'score':score,'eligible':eligible,
                    'gold':labels[model,f['cluster_id']],**{k:f[cost+'_'+k] for k in ['calls','tokens','unknown_token_rows']}})
            cal=[r for r in rows if r['split']=='calibration'];test=[r for r in rows if r['split']=='test'];by_strategy[strategy]=test
            ungated=strategy.endswith('_ungated');t=1. if ungated else None
            if not ungated:
                t,cs=select_threshold(cal,config['delta'],config['risk_target'],config['thresholds'])
                checks.extend({'model_id':model,'strategy':strategy,**c} for c in cs)
            mask=[r['eligible'] and t is not None and r['score']<=t for r in test]
            track='selection_fixed_canonical' if strategy in config['selection_strategies'] else 'decision_modification'
            base={'model_id':model,'strategy':strategy,'track':track}
            summary.append({**base,'threshold':t,'status':'ungated_baseline' if ungated else 'numerical_bound_pass_posthoc' if t is not None else 'no_threshold_passes',**summarize(test,mask,config['delta'])})
            for r,accept in zip(test,mask):decisions.append({**base,**r,'accepted':accept,'routed_action':r['action'] if accept else 'ESCALATE'})
            for threshold in config['thresholds']:
                mask=[r['eligible'] and r['score']<=threshold for r in test]
                curves.append({**base,'threshold':threshold,'diagnostic_only':True,**summarize(test,mask,config['delta'])})
            # Fixed target coverages are descriptive ranking comparisons, not deployed/certified thresholds.
            tie_rng=np.random.default_rng(config['random_seed']);tie=tie_rng.random(len(test))
            order=sorted([i for i,r in enumerate(test) if r['eligible']],key=lambda i:(test[i]['score'],tie[i]))
            random_order=sorted([i for i,r in enumerate(test) if r['eligible']],key=lambda i:tie[i])
            for coverage in config['matched_coverages']:
                requested=round(len(test)*coverage);chosen=order[:requested];mask=[i in chosen for i in range(len(test))]
                random_ids=random_order[:len(chosen)];rmask=[i in random_ids for i in range(len(test))]
                mr={**base,'target_coverage':coverage,'target_met':len(chosen)==requested,**summarize(test,mask,config['delta'])}
                mr['random_same_predictor_error']=summarize(test,rmask,config['delta'])['accepted_error'];matched.append(mr)
        # Fixed-canonical comparison at 50% coverage, only if both gates can reach the target.
        ref=by_strategy['confidence'];n=len(ref);rng=np.random.default_rng(config['random_seed']);tie=rng.random(n)
        def mask_at_half(rs):
            order=sorted([i for i,r in enumerate(rs) if r['eligible']],key=lambda i:(rs[i]['score'],tie[i]))
            if len(order)<n//2:return None
            return np.array([i in order[:n//2] for i in range(n)])
        refmask=mask_at_half(ref);indices=np.random.default_rng(config['random_seed']).integers(0,n,(config['bootstrap_samples'],n))
        for strategy in config['selection_strategies']:
            rs=by_strategy[strategy];mask=mask_at_half(rs)
            if mask is None or refmask is None:continue
            errors=np.array([r['action']!=r['gold'] for r in rs]);referrors=np.array([r['action']!=r['gold'] for r in ref]);a=mask[indices].sum(axis=1);z=refmask[indices].sum(axis=1);valid=(a>0)&(z>0)
            dif=(errors[indices]*mask[indices]).sum(axis=1)[valid]/a[valid]-(referrors[indices]*refmask[indices]).sum(axis=1)[valid]/z[valid]
            lo,hi=np.quantile(dif,[.025,.975]);point=errors[mask].mean()-referrors[refmask].mean()
            bootstrap.append({'model_id':model,'strategy':strategy,'reference':'confidence','coverage':.5,'error_difference':point,'ci_lower':lo,'ci_upper':hi,'replicates':int(valid.sum()),'scope':'descriptive cluster bootstrap of fixed selected masks; posthoc; no multiplicity correction'})
    for name,data in [('summary',summary),('calibration_checks',checks),('risk_coverage',curves),('matched_coverage',matched),('decisions',decisions),('paired_bootstrap_50',bootstrap)]:write_frame(pl.DataFrame(finite_json(data),infer_schema_length=None),out/(name+'.csv'))
    assert all(file_hash(Path(p))==h for p,h in hashes.items()),'Original study changed during analysis'
    report(out,config,summary,matched,curves)
    save_json({'complete':True,'new_api_calls':0,'posthoc':True,'formal_certification_claim':False,'original_hashes_unchanged':True,'models':4,'strategies_per_primary':len(all_rules),'summary_rows':len(summary),'decision_rows':len(decisions),'outputs_sha256':{str(p):file_hash(p) for p in out.iterdir() if p.is_file()}},out/'completion.json')
    print(f'Completed offline v2: {len(summary)} summaries, {len(decisions)} decisions. {out}')


def report(out,config,summary,matched,curves):
    configure_matplotlib()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    models=sorted({r['model_id'] for r in summary});fig,axes=plt.subplots(2,2,figsize=(12,9),layout='constrained')
    chosen=['confidence','sdi','confidence_sdi','agreement_gate','combined_gate']
    for model,ax in zip(models,axes.flat):
        for strategy in chosen:
            rows=[r for r in curves if r['model_id']==model and r['strategy']==strategy and r['accepted']];rows.sort(key=lambda r:r['coverage'])
            ax.plot([r['coverage'] for r in rows],[r['accepted_error'] for r in rows],marker='.',label=strategy)
        ax.axhline(.1,color='black',ls='--',alpha=.4);ax.set(title=model,xlabel='Automatic coverage',ylabel='Accepted error',xlim=(0,1),ylim=(0,1));ax.legend(fontsize=7)
    fig.savefig(out/'risk_coverage.png',dpi=180);fig.savefig(out/'risk_coverage.pdf');plt.close(fig)
    rows=[r for r in matched if r['target_coverage']==.5 and r['track']=='selection_fixed_canonical']
    content=['<!doctype html><html><head><meta charset="utf-8"><title>Router v2 exploratory results</title><style>body{font:15px system-ui;max-width:1200px;margin:30px auto}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd;padding:8px}img{width:100%}</style></head><body><h1>SDI-Router v2 — offline exploratory extension</h1><p>Original approved benchmark and judgments unchanged. No new API calls. All data were previously inspected: numerical bounds and bootstrap intervals below do not constitute fresh certification or confirmation.</p><h2>Calibrated policies</h2><p>Each candidate is fixed before this run; its threshold uses only the 80 calibration clusters. Test labels do not choose thresholds. The target is 10% accepted error with an 11-threshold correction, as a post-hoc numerical diagnostic.</p><table><tr><th>Model</th><th>Strategy</th><th>Status</th><th>Coverage</th><th>Accepted error</th><th>Calls/cluster</th></tr>']
    for r in summary:content.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['model_id'],r['strategy'],r['status'],f"{r['coverage']:.1%}",'undefined' if r['accepted_error'] is None else f"{r['accepted_error']:.1%}",r['calls_per_cluster']])+'</tr>')
    content+=['</table><h2>Risk–coverage curves (descriptive)</h2><img src="risk_coverage.png"><h2>Same canonical predictions at target 50% coverage</h2><p>A gate unable to reach 50% is marked; compare achieved coverage before comparing errors. Ranking ties use fixed random tie-breaking independent of labels. Random comparators use the same underlying predictor and eligibility pool.</p><table><tr><th>Model</th><th>Strategy</th><th>Actual coverage</th><th>Target met?</th><th>Accepted error</th><th>Random error</th><th>Calls</th></tr>']
    for r in rows:content.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['model_id'],r['strategy'],f"{r['coverage']:.1%}",r['target_met'],'undefined' if r['accepted_error'] is None else f"{r['accepted_error']:.1%}",'undefined' if r['random_same_predictor_error'] is None else f"{r['random_same_predictor_error']:.1%}",r['calls_per_cluster']])+'</tr>')
    content+=['</table><h2>Interpretation limits</h2><ul><li>Selection strategies keep the canonical prediction fixed. Modification strategies have their own plurality/ensemble baselines and must not be attributed to routing alone.</li><li>All ensemble-majority baseline rows reuse the same four-model ensemble in different primary contexts; they are not four independent studies.</li><li>Calls/tokens are full acquisition costs including rejected cases. Contrasts are never routing features; repeat calls are charged only to the repeat gate. New variant-generation and human-review costs are not measured.</li><li>Random comparison uses one seed; bootstrap differences are descriptive, uncorrected for multiple comparisons and conditional on the fixed selected masks.</li><li>Stable shared errors remain possible; neither agreement nor user approval proves correctness. Scenario overlap and policy-label ambiguity remain original-study limitations.</li><li>Do not select a rule from these test curves and call it calibrated. No-threshold cases escalate all inputs; accepted error is undefined at zero coverage.</li></ul><h2>Artifacts</h2>']
    for name in ['protocol.json','features.csv','summary.csv','calibration_checks.csv','risk_coverage.csv','matched_coverage.csv','paired_bootstrap_50.csv','decisions.csv']:content.append(f'<p><a href="{name}">{name}</a></p>')
    content.append('</body></html>');(out/'report.html').write_text('\n'.join(content))

if __name__=='__main__':main()
