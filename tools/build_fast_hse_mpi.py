"""Explicit host-MPI fast-PR HSE library build from a new prepared source.

PREPARED_FAST_SOURCE NEW_OUTPUT --jobs 2 --cmake-arg=... . Never runs on import.
Only the pinned explicit-routing fast-PR engine and host MPI are accepted.
"""
import argparse,hashlib,json,os,re,shlex,shutil,subprocess,sys
from pathlib import Path

FAST_COMMIT='c9e8ce431f43eefd4a88998134adb4796f8ec837'

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()


def locked_openblas(path, linked=None):
    """Validate the selected LP64 build and the actual linked provider."""
    import ctypes as c
    path = Path(path).resolve(strict=True)
    blas = c.CDLL(str(path))
    blas.openblas_get_config.restype = c.c_char_p
    config = blas.openblas_get_config().decode('ascii')
    flags = set(config.split())
    if (blas.openblas_get_parallel() != 0 or blas.openblas_get_num_threads() != 1
            or not {'USE_LOCKING', 'SINGLE_THREADED'} <= flags
            or flags.intersection({'USE_OPENMP', 'USE64BITINT'})):
        raise ValueError(f'expected locking, sequential LP64 OpenBLAS: {config}')
    if linked is not None:
        host = c.CDLL(str(linked))
        # Darwin dlsym(handle, ...) can find Accelerate through MPI even
        # when Mach-O's two-level imports explicitly bind to OpenBLAS.
        if sys.platform == 'darwin':
            deps = subprocess.check_output(['otool', '-L', str(linked)], text=True)
            providers = [Path(line.split(' (', 1)[0].strip()) for line in deps.splitlines()[1:]
                         if '/libopenblas' in line]
            if len(providers) != 1 or not providers[0].samefile(path):
                raise ValueError('unexpected linked OpenBLAS image')
            imports = subprocess.check_output(['nm', '-m', str(linked)], text=True)
            for symbol in ('zgemm_', 'zheev_'):
                if not re.search(r' _' + symbol + r' \(from libopenblas\)$', imports, re.M):
                    raise ValueError(f'unexpected two-level binding for {symbol}')
            symbols = ('openblas_get_config',)
        else:
            symbols = ('zgemm_', 'zheev_', 'openblas_get_config')
        for symbol in symbols:
            if c.cast(getattr(host, symbol), c.c_void_p).value != c.cast(getattr(blas, symbol), c.c_void_p).value:
                raise ValueError(f'unexpected linked provider for {symbol}')
    return dict(path=str(path), sha256=digest(path), config=config)


def preferred_openblas(cmake_args):
    """Prefer a verified sequential library in trusted build prefixes."""
    overrides = ('BLA_VENDOR', 'LAPACK_VENDOR_FLAGS', 'SALMON_REENTRANT_SEQUENTIAL_LAPACK',
                 'LAPACK_LIBRARIES', 'BLAS_LIBRARIES', 'USE_SCALAPACK', 'USE_EIGENEXA')
    prefixes = []
    for arg in cmake_args:
        key, _, value = arg.partition('=')
        key = key.split(':')[0].removeprefix('-D')
        if key in overrides and value.upper() not in ('', 'OFF', 'FALSE', '0'):
            return None
        if key == 'CMAKE_PREFIX_PATH':
            prefixes.extend(value.split(';'))
    if os.environ.get('BLA_VENDOR'):
        return None
    prefixes.extend(os.environ.get('CMAKE_PREFIX_PATH', '').split(os.pathsep))
    prefixes.append(sys.prefix)
    suffix = '.dylib' if sys.platform == 'darwin' else '.so'
    seen = set()
    for prefix in prefixes:
        if not Path(prefix).is_absolute():
            continue
        for sub in ('lib/openblas-serial', 'lib64', 'lib', ''):
            candidate = Path(prefix) / sub / ('libopenblas' + suffix)
            if not candidate.is_file() or candidate.resolve() in seen:
                continue
            seen.add(candidate.resolve())
            # A rejected threaded candidate must not load another runtime
            # into the actual build process.
            result = subprocess.run([sys.executable, '-I', '-c',
                "import runpy,sys;runpy.run_path(sys.argv[1])['locked_openblas'](sys.argv[2])",
                str(Path(__file__).resolve()), str(candidate)], stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, timeout=30,
                env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
            if result.returncode == 0:
                return candidate
    return None


def openmp_images(paths):
    """Allow aliases of one runtime. Reject independent copies of the same ABI."""
    libs = {Path(p).resolve() for p in paths
            if re.fullmatch(r'lib(?:omp|gomp|iomp5)(?:[-.][\w-]+)*\.(?:so(?:\.\d+)*|dylib)', Path(p).name)}
    if len(libs) > 1:
        raise ValueError(f'mixed OpenMP runtimes: {sorted(map(str, libs))}')
    return next(iter(libs), None)


def audit_linux_openmp(executable, library):
    """Inspect our newly linked ELF outputs, including transitive dependencies."""
    import ctypes
    paths = []
    for binary in (executable, library):
        listing = subprocess.check_output(['ldd', str(binary)], text=True)
        for line in listing.splitlines():
            if '=> not found' in line:
                raise ValueError(f'unresolved runtime dependency: {line.strip()}')
            path = line.split('=>', 1)[-1].strip().split(' (0x', 1)[0]
            if path.startswith('/'):
                paths.append(path)
    openmp_images(paths)
    handle = ctypes.CDLL(str(library))
    for line in Path('/proc/self/maps').read_text(encoding='utf-8', errors='surrogateescape').splitlines():
        fields = line.split(None, 5)
        if len(fields) == 6 and fields[5].startswith('/'):
            paths.append(fields[5])
    runtime = openmp_images(paths)
    return str(runtime) if runtime else None


def audit_shared_openmp(executable, library):
    """Check the final Darwin links, including flags injected by MPI wrappers."""
    import ctypes as c
    def dependencies(path):
        listing=subprocess.check_output(['otool','-L',str(path)],text=True)
        return [Path(line.strip().split(' (',1)[0]) for line in listing.splitlines()[1:]]

    def runtime(paths):
        libs=[p for p in paths if re.fullmatch(r'lib(?:gomp|omp|iomp5)(?:\.\d+)*\.dylib',p.name)]
        if len(libs)!=1 or not libs[0].is_absolute() or not libs[0].name.startswith('libomp.'):
            raise ValueError(f'ACE needs exactly one LLVM OpenMP runtime, found {libs}')
        return libs[0].resolve(strict=True)

    expected=runtime(dependencies(executable))
    for binary in (executable,library):
        deps=dependencies(binary)
        blas=[p for p in deps if p.name.startswith('libopenblas')]
        if len(blas)!=1 or runtime(deps)!=expected or runtime(dependencies(blas[0]))!=expected:
            raise ValueError(f'OpenBLAS and {binary} must share libomp')
    # Detect a second runtime pulled in indirectly by another dependency.
    handle=c.CDLL(str(library))
    dyld=c.CDLL(None)
    name=dyld._dyld_get_image_name
    name.argtypes=[c.c_uint32]
    name.restype=c.c_char_p
    images=[Path(os.fsdecode(name(i))) for i in range(dyld._dyld_image_count())]
    if runtime(images)!=expected:
        raise ValueError('loaded OpenMP runtime differs from the linked runtime')
    return str(expected)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--jobs',type=int,default=2);p.add_argument('--cmake-arg',action='append',default=[])
    p.add_argument('--sequential-openblas',type=Path,
                   help='shared LP64 OpenBLAS built with USE_THREAD=0 USE_LOCKING=1')
    a=p.parse_args();root=Path(__file__).resolve().parents[1];source=a.source.resolve();out=a.output.resolve()
    marker_path=source/'salmonpy-hse-rt-state.json';marker=json.loads(marker_path.read_text(encoding='utf-8'))
    if (marker.get('upstream_commit')!=FAST_COMMIT or not marker.get('explicit_rt_routing')
        or marker.get('status')!='prepared-and-source-audited'):
        raise ValueError('new prepared explicit-routing fast-PR source required')
    if os.name!='posix' or a.jobs<1:raise ValueError('POSIX host and positive build workers required')
    if out.is_relative_to(source) or out.is_relative_to(root):raise ValueError('new external output directory required')
    checker=root/'tools/check_forbidden_eigensolvers.py'
    subprocess.run([sys.executable,str(checker),'--source-root',str(source/'src')],check=True)
    selected = None
    candidate = a.sequential_openblas or preferred_openblas(a.cmake_arg)
    if candidate:
        selected = locked_openblas(candidate)
        if ';' in selected['path']:
            raise ValueError('OpenBLAS path cannot contain CMake list separators')
        a.cmake_arg.append('-DSALMON_REENTRANT_SEQUENTIAL_LAPACK=' + selected['path'])
    out.mkdir(parents=True,exist_ok=False);build=out/'build';staged=out/'src';staged.mkdir()
    pic=out/'pic.cmake';pic.write_text('add_compile_options(-fPIC)\n', encoding='utf-8')
    commands=[]
    with (out/'build.log').open('w', encoding='utf-8') as log:
        def run(cmd,**kw):
            cmd=list(map(str,cmd));commands.append(cmd)
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,**kw)
        run(['cmake','-G','Unix Makefiles','-S',source,'-B',build,*a.cmake_arg,
             '-DCMAKE_PROJECT_SALMON_INCLUDE='+str(pic),'-DCMAKE_POSITION_INDEPENDENT_CODE=ON',
             '-DUSE_HSE=ON','-DUSE_MPI=ON'])
        run(['cmake','--build',build,'-j',str(a.jobs)])
        config=(build/'config.h').read_text(encoding='utf-8')
        if not all(re.search(r'^#define '+f+r'\b',config,re.M) for f in ('USE_HSE','USE_MPI')):
            raise ValueError('MPI fast HSE build required')
        for f in ('USE_OPENACC','USE_FFTW','USE_SCALAPACK','USE_EIGENEXA'):
            if re.search(r'^#define '+f+r'\b',config,re.M):raise ValueError('unsupported profile: '+f)
        adapters=root/'salmonpy/native_adapters'
        if not adapters.exists():adapters=root.parent/'native_adapters'
        names=['hse_model_inputs','hse_checkpoint','tddft_context','fast_hse_mpi','parallel_bridge']
        if (build/'src/CMakeFiles/salmon.dir/salmonpy/parallel_bridge.f90.o').is_file():
            names.remove('parallel_bridge')
        if not (build/'src/CMakeFiles/salmon.dir/io/step_output.f90.o').is_file():
            names.insert(1,'step_output')
        for name in names:
            path=(source/'src/salmonpy/parallel_bridge.f90' if name=='parallel_bridge'
                  else source/'src/io/step_output.f90' if name=='step_output'
                  else adapters/(name+'.f90'))
            shutil.copy2(path,staged/(name+'.f90'))
        shutil.copy2(adapters/'fast_hse_handles.h',staged/'fast_hse_handles.h')
        flags=(build/'src/CMakeFiles/salmon.dir/flags.make').read_text(encoding='utf-8')
        options=[x for x in shlex.split(re.search(r'^Fortran_FLAGS\s*=\s*(.*)$',flags,re.M)[1]) if not x.startswith('-J')]
        includes=shlex.split(re.search(r'^Fortran_INCLUDES\s*=\s*(.*)$',flags,re.M)[1])
        fc=re.search(r'^CMAKE_Fortran_COMPILER:[^=]*=(.*)$',(build/'CMakeCache.txt').read_text(encoding='utf-8'),re.M)[1].strip()
        run([sys.executable,checker,'--source-root',staged])
        for name in names:
            run([fc,*options,'-fPIC','-I'+str(out),*includes,'-J'+str(out),'-c',staged/(name+'.f90'),'-o',out/(name+'.o')],cwd=out)
        run([sys.executable,checker,'--object-tree',build]);run([sys.executable,checker,'--object-tree',out])
        link=shlex.split((build/'src/CMakeFiles/salmon.dir/link.txt').read_text(encoding='utf-8'))
        library=out/('libsalmonpy_fast_hse.dylib' if sys.platform=='darwin' else 'libsalmonpy_fast_hse.so')
        link[link.index('-o')+1]=str(library)
        link=[x for x in link if x!='CMakeFiles/salmon.dir/main.f90.o']
        link[1:1]=[str(out/(n+'.o')) for n in names]
        from build_embedded_tddft import mpi_link_command
        run(mpi_link_command(link,shared=True),cwd=build/'src')
    r={'schema':'salmonpy.fast-hse-mpi/1','status':'built-and-audited','library':str(library),
       'sha256':digest(library),'origin_sha256':digest(build/'salmon'),'source':marker,
       'source_marker_sha256':digest(marker_path),'source_hashes':{str(x.relative_to(source)):digest(x) for x in sorted((source/'src').rglob('*')) if x.is_file()},
       'adapter_hashes':{x.name:digest(x) for x in staged.iterdir()},'commands':commands,
       'scope':'host MPI HSE: k ownership or full-k HSE06 ordinary-ACE orbital ownership; generation-checked shared models; same-topology rank-local checkpoint',
       'handle_abi':{'protocol':1,'header':'fast_hse_handles.h','shared_immutable_model':True,'main_thread_collective':True}}
    if re.search(r'^#define EXX_ACE_SHARED_OPENMP\b',config,re.M):
        r['ace_openmp_runtime']=audit_shared_openmp(build/'salmon',library)
    elif sys.platform.startswith('linux'):
        r['ace_openmp_runtime']=audit_linux_openmp(build/'salmon',library)
    elif sys.platform=='darwin':
        import ctypes as c
        handle=c.CDLL(str(library))
        dyld=c.CDLL(None)
        name=dyld._dyld_get_image_name
        name.argtypes=[c.c_uint32]
        name.restype=c.c_char_p
        image=openmp_images(os.fsdecode(name(i)) for i in range(dyld._dyld_image_count()))
        r['ace_openmp_runtime']=str(image) if image else None
    r['ace_sequential_blas']=bool(re.search(r'^#define EXX_SEQUENTIAL_BLAS\b',config,re.M))
    if selected:
        if not r['ace_sequential_blas'] or selected != locked_openblas(selected['path'], library):
            raise ValueError('sequential OpenBLAS selection changed during build')
        r['ace_openblas'] = selected
        r['ace_openblas_selection'] = 'explicit' if a.sequential_openblas else 'automatic'
    r['ace_thread_policy'] = 'outer-first'
    # One build can serve field and material rank groups. Keep the executable
    # fingerprint separate from the host-library fingerprint.
    if (build/'src/CMakeFiles/salmon.dir/maxwell/embedded_eh.f90.o').is_file():
        import ctypes as c
        probe=c.CDLL(str(library))
        probe.sp_eh_checkpoint_protocol.argtypes=[]
        probe.sp_eh_checkpoint_protocol.restype=c.c_int
        if probe.sp_eh_checkpoint_protocol()!=1:raise ValueError('unsupported compiled field protocol')
        r['field_abi']={'protocol':1,'scheme':'salmonpy.eh-centered-current/1'}
    if (build/'src/CMakeFiles/salmon.dir/gs/main_dft.f90.o').is_file():
        import ctypes as c
        probe=c.CDLL(str(library))
        protocol=getattr(probe,'sp_gs_protocol',None)
        if protocol is not None:
            protocol.argtypes=[];protocol.restype=c.c_int
            if protocol()!=1:raise ValueError('unsupported compiled GS protocol')
            r['gs_abi']={'protocol':1,'modes':['import'],'arrays':['density','occupations','orbitals']}
            compute=getattr(probe,'sp_gs_compute_protocol',None)
            if compute is not None:
                compute.argtypes=[];compute.restype=c.c_int
                if compute()==1:
                    r['gs_abi']['modes'].append('run')
                    r['gs_abi']['arrays'].extend(['eigenvalues','forces'])
            memory=getattr(probe,'sp_fast_hse_memory_gs_protocol',None)
            if memory is not None:
                memory.argtypes=[];memory.restype=c.c_int
                if memory()!=1:raise ValueError('unsupported compiled memory GS protocol')
                r['gs_abi']['memory_rt']=1
    pz = getattr(probe, 'sp_molecular_gs_pz_protocol', None)
    if pz is not None:
        pz.argtypes = []
        pz.restype = c.c_int
        if pz() == 1:
            r['gs_abi']['molecular_pz_rt'] = 1
    executable_record={'schema':'salmonpy.runtime-build/1','status':'built-and-audited',
        'executable':str(build/'salmon'),'sha256':r['origin_sha256'],
        'build_configuration':{'mpi_enabled':True,'hse_enabled':True},
        'source':marker,'source_marker_sha256':r['source_marker_sha256']}
    (out/'executable-build.json').write_text(json.dumps(executable_record,indent=2)+'\n', encoding='utf-8')
    (out/'build.json').write_text(json.dumps(r,indent=2)+'\n', encoding='utf-8');print(out/'build.json')


if __name__=='__main__':main()
