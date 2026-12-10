"""Reproduce the controlled statistical demonstrations in HDSR Section 6.

No LLM is queried. These results are not an AI benchmark or clinical evidence.
Run: python reproduce_cases.py --out results
"""
from pathlib import Path
import argparse
import csv
import json
import platform
import numpy as np
import scipy
from scipy.special import expit
from scipy.stats import norm, rankdata

SEED = 20260930

def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def auc_and_se(negative, positive):
    """Two-sample AUC and influence-function SE; continuous scores, no ties."""
    n0, n1 = len(negative), len(positive)
    ranks = rankdata(np.r_[negative, positive])
    auc = (ranks[n0:].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)
    v1 = np.searchsorted(np.sort(negative), positive, side='left') / n0
    v0 = 1 - np.searchsorted(np.sort(positive), negative, side='right') / n1
    se = np.sqrt(v1.var(ddof=1) / n1 + v0.var(ddof=1) / n0)
    return float(auc), float(se)

def case1():
    absolute = np.array([[10,10,80], [5,5,90], [10,10,180], [20,20,360]], dtype=float)
    relative = absolute / absolute.sum(axis=1, keepdims=True)
    clr = np.log(relative) - np.log(relative).mean(axis=1, keepdims=True)
    assert np.allclose(relative[1:], relative[1])
    assert np.allclose(np.log(relative[:,0] / relative[:,1]), 0)
    assert np.isclose(clr[2,0] - clr[0,0], -np.log(2.25)/3)
    names = ['Reference', 'Comparison world 1', 'Comparison world 2', 'Comparison world 3']
    return [dict(scenario=names[i], A=float(a[0]), B=float(a[1]), C=float(a[2]),
                 total=float(a.sum()), pA=float(p[0]), pB=float(p[1]), pC=float(p[2]),
                 A_fold_change=float(a[0]/absolute[0,0]),
                 log_A_over_B=float(np.log(p[0]/p[1])), clr_A=float(clr[i,0]))
            for i,(a,p) in enumerate(zip(absolute,relative))]

def case2(rng, per_class=50000):
    # Balanced, independent subjects. X is available at time 0; L only after Y.
    x0, x1 = rng.normal(-.5,1,per_class), rng.normal(.5,1,per_class)
    l0, l1 = rng.normal(0,.25,per_class), rng.normal(1,.25,per_class)
    # Known population discriminant, so no fitting or tuning occurs.
    scores = [('Baseline X', x0, x1, norm.cdf(1/np.sqrt(2)), True),
              ('Post-outcome L', l0, l1, norm.cdf(1/(np.sqrt(2)*.25)), False),
              ('Combined oracle score', x0+16*(l0-.5), x1+16*(l1-.5),
               norm.cdf(np.sqrt(17/2)), False)]
    rows=[]
    for name, neg, pos, exact, eligible in scores:
        estimate, se=auc_and_se(neg,pos)
        assert abs(estimate-exact) < 6*se + 1e-4
        rows.append(dict(score=name, subjects_per_class=per_class,
                         exact_population_auc=float(exact), simulated_auc=estimate,
                         monte_carlo_se=se, available_at_prediction_time=eligible))
    # The baseline Bayes probability is expit(X) for this balanced Gaussian model.
    assert np.isfinite(expit(np.r_[x0,x1])).all()
    return rows

def case3(rng, replications=50000, m=100, alpha=.05):
    z=rng.standard_normal((replications,m))
    maxima=np.abs(z).max(axis=1)
    critical=norm.isf(alpha/2)
    bonf=norm.isf(alpha/(2*m))
    # Given the selected index and independent equal-sized confirmation data,
    # its null Z statistic is a fresh N(0,1). No feedback/reselection is allowed.
    confirmation=rng.standard_normal(replications)
    methods=[('One prespecified test', np.abs(z[:,0])>critical, alpha),
             ('Report smallest unadjusted p value', maxima>critical, 1-(1-alpha)**m),
             ('Bonferroni across the full fixed family', maxima>bonf, 1-(1-alpha/m)**m),
             ('One independent confirmation test', np.abs(confirmation)>critical, alpha)]
    rows=[]
    for method,rejected,exact in methods:
        rate=float(rejected.mean()); se=float(np.sqrt(exact*(1-exact)/replications))
        assert abs(rate-exact)<6*se+1/replications
        rows.append(dict(method=method,m=m,replications=replications,
                         exact_null_false_claim_probability=float(exact),
                         simulated_probability=rate,monte_carlo_se=se))
    coverage=dict(m=m,selected_unadjusted_95_interval_coverage=float((1-alpha)**m),
                  selected_bonferroni_interval_coverage=float((1-alpha/m)**m),
                  unadjusted_critical=float(critical),bonferroni_critical=float(bonf))
    # Positive control: a prespecified member of the family has a true effect
    # of five standard errors. Its adjusted test is assessed, not winner selection.
    positive=rng.normal(5,1,replications)
    exact_power=norm.sf(bonf-5)+norm.cdf(-bonf-5)
    rate=float((np.abs(positive)>bonf).mean())
    se=float(np.sqrt(exact_power*(1-exact_power)/replications))
    assert abs(rate-exact_power)<6*se+1/replications
    power=dict(effect_in_standard_error_units=5,exact_bonferroni_power=float(exact_power),
               simulated_bonferroni_power=rate,monte_carlo_se=se,
               interpretation='Power for a prespecified nonzero member of the family; not winner recovery')
    return rows,coverage,power

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('results'))
    args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    seeds=np.random.SeedSequence(SEED).spawn(2)
    a=case1(); b=case2(np.random.default_rng(seeds[0]))
    c,coverage,power=case3(np.random.default_rng(seeds[1]))
    write_csv(args.out/'case1_compositions.csv',a)
    write_csv(args.out/'case2_prediction.csv',b)
    write_csv(args.out/'case3_search.csv',c)
    results=dict(seed=SEED,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                 evidence_type='Controlled statistical demonstrations; no AI model was evaluated',
                 case1=a,case2=b,case3=c,case3_coverage=coverage,case3_positive_control=power)
    (args.out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))

if __name__=='__main__':
    main()
