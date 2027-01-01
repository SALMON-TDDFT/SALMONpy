from pathlib import Path as P
import sys,subprocess as sp,json,hashlib,platform
import numpy as np
from PIL import Image
import salmonpy
root=P(salmonpy.__file__).resolve()
assert root.is_relative_to(P(sys.prefix).resolve())
p=root.parent/'tutorials'/'thin-film'
def run(*args):sp.run([sys.executable,'-I','-u',*args],check=True)
run('-m','salmonpy.examples.si_intro','prepare','intro','--runtime-artifact','runtime.zip')
for folder,opts in [('demo',[]),('speed',['--benchmark'])]:
 run(p/'film.py','intro/runtime',p/'film.json',folder,*opts)
for i in range(5):
 a,b=[P(f)/f'spectrum-{i}.csv' for f in ['demo','speed']]
 assert a.read_bytes()==b.read_bytes()
 data=np.loadtxt(a,delimiter=',',skiprows=1)
 assert data.shape==(121,7) and np.isfinite(data).all()
 assert np.allclose(data[:,0],np.arange(420,781,3))
 assert np.allclose(data[:,1:4].sum(axis=1),1)
 for k in ['film','vacuum']:
  with np.load(f'demo/{i}-{k}.npz') as x,np.load(f'speed/{i}-{k}.npz') as y:
   for name in ['E','H','t','x']:
    assert np.isfinite(x[name]).all()
    actual=x[name] if name=="t" else x[name][:2]
    assert actual.shape==y[name].shape and actual.tobytes()==y[name].tobytes()
err=json.loads(P('demo/comparison.json').read_bytes())
maxerr=[max(v['max_abs_error']) for v in err]
assert maxerr[0]>maxerr[1]>maxerr[2] and maxerr[-1]<.002025
assert max(err[-1]['change'])<max(err[-2]['change'])
for n in ['fields.png','spectra.png','fields.gif']:
 with Image.open('demo/'+n) as im:
  if n.endswith('gif'):assert im.n_frames==241
  for i in range(im.n_frames):im.seek(i);im.load()
P('slab.json').write_text(json.dumps(dict(host=platform.platform(),wheel=sys.argv[1],sha=sys.argv[2],zip=sys.argv[3],errors=maxerr)))
