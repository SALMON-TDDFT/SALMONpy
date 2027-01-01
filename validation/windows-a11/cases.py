import json,hashlib,platform,subprocess as sp,sys,time
from pathlib import Path as P
import numpy as np
import salmonpy
from salmonpy.examples.si_intro import _assets
assert P(salmonpy.__file__).resolve().is_relative_to(P(sys.prefix).resolve())
ref=_assets()['expected.json']
assert hashlib.sha256(ref).hexdigest()=='cfdd5f5629ee026efc0c184ac85f643b02640f5c2e808c014ab4aab8a679966b'
ref=json.loads(ref)
summary=dict(host=platform.platform(),python=sys.version,wheel=sys.argv[1],sha=sys.argv[2],zip=sys.argv[3])
print(summary)
def example(name,*args):
 sp.run([sys.executable,'-I','-m','salmonpy.examples.'+name,*args],check=True,timeout=1500)
example('si_intro','prepare','intro','--runtime-artifact','runtime.zip')
for name in ('si_intro','configured_si','ase_tddft'):
 t=time.monotonic()
 if name=='si_intro':
  example(name,'run','intro','--threads','1','--memory-budget-gib','4')
  d=P('intro/result')
 else:
  example(name,'intro/runtime',name)
  d=P(name)
 report=json.loads((d/'report.json').read_bytes())
 v=report.get('comparison',report.get('validation'))
 assert v['passed'] and 0<=v['energy_absolute_error_hartree']<=ref['energy_atol']
 x=np.load(d/'current.npz')
 j=x['current']
 assert j.shape==(21,3) and np.isfinite(j).all()
 np.testing.assert_allclose(j,ref['current'],atol=ref['current_atol'],rtol=ref['current_rtol'])
 np.testing.assert_allclose(x['time'],ref['time'],atol=2e-12,rtol=0)
 if name=='si_intro':first=j.copy()
 summary[name]=dict(energy=v['energy_absolute_error_hartree'],current=float(np.max(abs(j-ref['current']))),time=float(np.max(abs(x['time']-ref['time']))),same=j.tobytes()==first.tobytes(),seconds=time.monotonic()-t)
 print(name,summary[name])
 P('summary.json').write_text(json.dumps(summary,indent=2))
