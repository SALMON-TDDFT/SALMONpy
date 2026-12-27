"""Leave each (Nr,Nk) mesh out, including every symmetry and band count."""
import csv
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from salmonpy._exchange_estimate import PROFILE, layout, features, estimate, decision

metrics = ['kfft_ms','pair_ms','kfft_peak_MiB','pair_peak_MiB']


def fit(samples):
    profile = {}
    for metric in metrics:
        x = np.array([features(a,metric) for a,r in samples])
        y = np.array([float(r[metric]) for a,r in samples])
        if metric.endswith('_ms'):
            coef = np.linalg.lstsq(x,np.log(y),rcond=None)[0]
        else:
            # Relative least squares with a positive baseline and nonnegative array costs.
            x = x/y[:,None]
            best = np.inf
            for mask in range(1,2**x.shape[1],2):
                cols = [i for i in range(x.shape[1]) if mask>>i&1]
                trial = np.zeros(x.shape[1])
                trial[cols] = np.linalg.lstsq(x[:,cols],np.ones(len(y)),rcond=None)[0]
                loss = np.sum((x@trial-1)**2)
                if min(trial)>=0 and trial[0]>0 and loss<best:
                    best,coef = loss,trial
        profile[metric] = coef.tolist()
    return profile


def validate(paths,out):
    samples = {}
    for path in paths:
        with open(path) as f:
            for r in csv.DictReader(f):
                key = int(r['n']),int(r['m']),int(r.get('nb',16)),r['group']
                a = layout(*key[:3],'z' if key[3]=='32' else 'cubic',16,column_groups=3)
                for k in ('stars','jobs','kfft_fft','pair_fft','kfft_traffic_MiB','pair_traffic_MiB'):
                    if a[k]!=float(r[k]):
                        raise ValueError((key,k,a[k],r[k]))
                samples.setdefault(key,(a,r))
    if len(samples)!=50:
        raise ValueError(len(samples))
    results = []
    for key,(a,r) in samples.items():
        model = fit([v for k,v in samples.items() if k[:2]!=key[:2]])
        est = estimate(a,model)
        best = min(('kfft','pair'),key=lambda t:float(r[t+'_ms']))
        row = dict(**est,best=best)
        for metric in metrics:
            row['actual_'+metric] = float(r[metric])
        results.append(row)
    for metric in metrics:
        errors = np.array([abs(r[metric]/r['actual_'+metric]-1) for r in results])
        print(metric,'median, mean, max %',np.round(100*np.array([np.median(errors),errors.mean(),max(errors)]),2))
    print('correct,ask,total',sum(r['method']==r['best'] for r in results),
          sum(not r['method'] for r in results),len(results))
    for r in results:
        if r['method']!=r['best']:
            print(*(r[k] for k in ('n','m','nb','group','method','best')),round(r['actual_kfft_ms']/r['actual_pair_ms'],2))
    with out.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    for metric, coefficients in fit(list(samples.values())).items():
        np.testing.assert_allclose(coefficients, PROFILE[metric], rtol=1e-8, atol=1e-10)


if __name__=='__main__':
    for k,p in [(10,11),(11,10),(10,10)]:
        assert decision(k,p)==(None,'ask_user')
        for method in ('pair','kfft'):
            assert decision(k,p,method)==(method,'explicit')
    assert decision(10,11.001)[0]=='kfft'
    assert decision(11.001,10)[0]=='pair'
    assert decision(1,10,'pair')[0]=='pair'
    validate(sys.argv[1:-1],Path(sys.argv[-1]))
