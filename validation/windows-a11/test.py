import json,sys,platform,os,hashlib,subprocess as sp,venv,shutil
from pathlib import Path as P
base=P.cwd()
work=base/'result'
work.mkdir()
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
tag={'darwin':'macosx','win32':'win_amd64','linux':'manylinux'}[sys.platform]
wheel,=base.glob('*'+tag+'*.whl')
hashes={f:d for d,f in (line.split() for line in P('SHA256SUMS').read_text().splitlines())}
import zipfile
assert h(wheel)==hashes[wheel.name]
with zipfile.ZipFile(wheel) as z:
 pins=json.loads(z.read('salmonpy/examples/si_intro_data/provenance.json'))['runtime_artifacts']
entry,=[e for e in pins if e['platform']['system']==platform.system().lower()]
outer=work/'runtime.zip'
shutil.copy(base/(entry['name']+'.zip'),outer)
assert h(outer)==entry['outer_sha256']==hashes[entry['name']+'.zip']
env=base/'fresh'
venv.create(env,with_pip=True)
py=env/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
for k in ('PYTHONPATH','LD_LIBRARY_PATH','DYLD_LIBRARY_PATH','PYTHONHOME'):os.environ.pop(k,None)
os.chdir(work)
def run(*args):
 print(args,flush=True)
 sp.run([py,'-I',*args],check=True)
run('-m','pip','install','--only-binary=:all:','--no-cache-dir',wheel)
run('-m','pip','check')
run('-m','salmonpy.quickstart')
run('-m','pip','install','--only-binary=:all:','--no-cache-dir','ase==3.29.0','f90nml','matplotlib','pillow')
run('-m','pip','check')
P('freeze.txt').write_bytes(sp.check_output([py,'-I','-m','pip','freeze']))
os.environ['PATH']=str(py.parent)+os.pathsep+(os.environ['SystemRoot']+'\\System32;'+os.environ['SystemRoot'] if os.name=='nt' else '/usr/bin:/bin')
run('-u',base/(sys.argv[1]+'.py'),wheel.name,h(wheel),h(outer))
