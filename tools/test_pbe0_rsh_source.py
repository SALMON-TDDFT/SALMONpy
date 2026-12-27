"""Explicit, GS-free source validation. Does not run on import or automatic physics CI."""
from pathlib import Path
import argparse,subprocess,shlex,os,json,hashlib

def main():
    p=argparse.ArgumentParser(description="GS-free PBE0/RSH kernel and owned-input checks against an explicitly built MPI runtime")
    p.add_argument('build',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--launcher',default='mpiexec');p.add_argument('--ranks',type=int,nargs='+',default=[1,2])
    a=p.parse_args()
    if any(n<1 for n in a.ranks):p.error('positive rank counts required')
    r=Path(__file__).resolve().parents[1];b=a.build.resolve();w=a.output.resolve();w.mkdir(exist_ok=False)
    checker=r/'tools/check_forbidden_eigensolvers.py'
    cache=dict(line.split('=',1) for line in (b/'CMakeCache.txt').read_text(encoding='utf-8').splitlines() if '=' in line and not line.startswith(('#','//')))
    actual_source=Path(cache['CMAKE_HOME_DIRECTORY:INTERNAL'])
    subprocess.run(['python3',str(checker),'--source-root',str(actual_source/'src')],check=True)
    subprocess.run(['python3',str(checker),'--source-root',str(r/'runtime/sources/solver/src')],check=True)
    subprocess.run(['python3',str(checker),'--source-root',str(r/'tests/native')],check=True)
    link_compiler=shlex.split((b/'src/CMakeFiles/salmon.dir/link.txt').read_text(encoding='utf-8'))[0]
    source=r/'tests/native/test_pbe0_rsh_inputs.f90';obj=w/'test.o';exe=w/'test'
    subprocess.run([link_compiler,'-cpp','-fopenmp','-ffree-line-length-none','-I'+str(b),'-c',str(source),'-o',str(obj)],check=True)
    subprocess.run(['python3',str(checker),'--object-tree',str(b)],check=True)
    subprocess.run(['python3',str(checker),'--object-tree',str(w)],check=True)
    link=shlex.split((b/'src/CMakeFiles/salmon.dir/link.txt').read_text(encoding='utf-8'));cmd=[];skip=False
    for arg in link:
     if skip:skip=False;continue
     if arg=='-o':skip=True;continue
     if arg=='CMakeFiles/salmon.dir/main.f90.o':continue
     if arg.endswith('.o'):assert (b/'src'/arg).resolve().is_relative_to(b)
     cmd.append(arg)
    subprocess.run([*cmd,str(obj),'-o',str(exe)],cwd=b/'src',check=True)
    (w/'Si_rps.dat').write_bytes((r/'salmonpy/examples/si_intro_data/Si_rps.dat').read_bytes())
    for name,material in [('first','Si'),('second','LiF')]:
     (w/(name+'.rsh')).write_bytes((r/'runtime/sources/solver/samples/rsh_parameters/skone2016'/(material+'-erfc-fit.rsh')).read_bytes())
     text=f'''&calculation theory='dft' /
    &control sysname='{name}' /
    &units unit_system='au' /
    &parallel nproc_k=1,nproc_ob=1,nproc_rgrid=1,1,1 /
    &system yn_periodic='y',al=10,10,10,nstate=2,nelec=2,nelem=1,natom=1 /
    &pseudo izatom=14,lloc_ps=2,file_pseudo='Si_rps.dat' /
    &functional xc='pbe0',yn_hse_wannier='n',exx_pre_scf_threshold=0,exx_ace_support='occupied',pbe0_rsh_file='{name}.rsh' /
    &rgrid num_rgrid=16,16,16 /
    &kgrid num_kgrid=2,2,2 /
    &scf nscf=1 /
    &atomic_coor
    'Si' 0 0 0 1
    /
    '''
     (w/(name+'.inp')).write_text(text, encoding='utf-8')
    kernel_object=w/'kernel-test.o';kernel_exe=w/'kernel-test'
    subprocess.run([link_compiler,'-cpp','-fopenmp','-ffree-line-length-none','-I'+str(b),'-c',str(r/'tests/native/test_pbe0_rsh_kernel.f90'),'-o',str(kernel_object)],check=True)
    subprocess.run(['python3',str(checker),'--object-tree',str(w)],check=True)
    subprocess.run([*cmd,str(kernel_object),'-o',str(kernel_exe)],cwd=b/'src',check=True)
    kernel_run=subprocess.run([str(kernel_exe)],cwd=w,env={**os.environ,'OMP_NUM_THREADS':'1'},text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=True)
    (w/'kernel.log').write_text(kernel_run.stdout, encoding='utf-8')
    results=[]
    for ranks in a.ranks:
     env={**os.environ,'OMP_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
     command=[str(exe),'first.inp','second.inp']
     if ranks>1:command=[a.launcher,'-n',str(ranks),*command]
     result=subprocess.run(command,cwd=w,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
     (w/f'ranks{ranks}.log').write_text(result.stdout, encoding='utf-8')
     print(result.stdout[-2200:],flush=True)
     assert result.returncode==0,(ranks,result.returncode)
     results.append(dict(ranks=ranks,passed=True))
    symmetry_object=w/'symmetry-test.o';symmetry_exe=w/'symmetry-test'
    subprocess.run([link_compiler,'-cpp','-fopenmp','-ffree-line-length-none','-I'+str(b),'-c',str(r/'tests/native/test_hse_symmetry_resources.f90'),'-o',str(symmetry_object)],check=True)
    subprocess.run(['python3',str(checker),'--object-tree',str(w)],check=True)
    subprocess.run([*cmd,str(symmetry_object),'-o',str(symmetry_exe)],cwd=b/'src',check=True)
    symmetry=[]
    for functional,cell in [('hse06','orthogonal'),('rsh','orthogonal'),('rsh','skew'),('pbe0','orthogonal'),('pbe0','skew')]:
        for ranks in a.ranks:
            for mode in (('ace','full','gs') if functional=='pbe0' else ('ace','full','learned','gs')):
                for algorithm in ('pair','orbits'):
                    case=w/f'{functional}-{cell}-{ranks}-{mode}-{algorithm}';case.mkdir()
                    command=[str(symmetry_exe),mode,'poison',algorithm,functional,cell]
                    if ranks>1:command=[a.launcher,'-n',str(ranks),*command]
                    result=subprocess.run(command,cwd=case,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
                    (case/'run.log').write_text(result.stdout, encoding='utf-8')
                    if result.returncode:raise RuntimeError(str(case)+': '+result.stdout[-1600:])
                    symmetry.append(dict(functional=functional,cell=cell,ranks=ranks,mode=mode,algorithm=algorithm,passed=True))
    (w/'validation.json').write_text(json.dumps(dict(passed=True,GS_calculations=0,kernel=True,symmetry=symmetry,executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),tests=results),indent=2)+'\n', encoding='utf-8')

if __name__=='__main__':main()
