"""Retained GS on explicit host MPI. Import never loads/builds a runtime."""
from .runtime import _hash
import ctypes as c
from dataclasses import dataclass
import hashlib
import json
import math
import os
import platform
import sys
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import warnings
import numpy as np
from .errors import InputError, InputTypeError, RuntimeFailure, NumericalError
from .sbe import _integer

__all__=['NativeGSBackend','NativeGSSession','NativeGSState','NativeGSArray','NativeGSInfo','NativeSCFSnapshot',
         'material_context']


def material_context(comm):
    """Single material on an existing dedicated communicator. Caller owns comm."""
    from .distributed import SolverGroup
    group = SolverGroup('material', range(comm.size), (0,))
    return SimpleNamespace(solver_comm=comm, group=group, closed=False, _dependents=0)


def _agree(comm,error):
    errors=comm.allgather(error)
    if any(errors):raise InputError('retained GS admission: '+str(errors))


def _configure(lib):
    from .api import _bind_gs_operations, _GS_CORE
    _bind_gs_operations(lib,tuple('sp_gs_'+name for name in _GS_CORE))
    if lib.sp_gs_protocol()!=1:raise InputError('unsupported retained GS protocol')


def _molecular_grid(grid, parts):
    ranks = math.prod(parts)
    # The isolated Coulomb transform distributes each doubled axis across the team.
    for length, parts in zip(grid, parts):
        if length > 2048 or length % parts or length // parts < 4 or (2*length) % ranks:
            raise InputError('incompatible molecular FFT grid, halo or spatial rank count')
        for prime in (2, 3, 5):
            while length % prime == 0:
                length //= prime
        if length != 1:
            raise InputError('molecular spatial FFT requires grid factors 2, 3, 5')


def _molecular_compute_api(lib, backend, xc='b3lyp', spin_orbit=False):
    symbol = 'sp_gs_molecular_pbe0_protocol' if xc == 'pbe0' else 'sp_gs_molecular_scf_protocol'
    probe = getattr(lib, symbol, None)
    if probe is None:
        raise InputError('molecular SCF requires a matching calculation library')
    probe.argtypes = []
    probe.restype = c.c_int
    layout = tuple(backend.decomposition)
    if layout[0] != 1:
        raise InputError('molecular SCF has one sampling point; use k ownership one')
    # Protocol 1 binaries run molecular SCF on one full-grid rank only.
    if probe() not in ((1, 2) if layout == (1, 1, 1, 1, 1) else (2,)):
        raise InputError('unsupported molecular SCF protocol for this MPI layout; rebuild with current sources')
    # The spatial isolated exchange is scalar-only; spinors use orbital ownership.
    if spin_orbit and math.prod(layout[2:]) > 1:
        raise InputError('molecular SOC uses orbital MPI; spatial ownership is scalar-only')



def _molecular_import_api(lib, backend, states):
    probe = getattr(lib, 'sp_gs_molecular_import_protocol', None)
    if probe is None:
        raise InputError('molecular GS import requires a matching calculation library')
    probe.argtypes = []
    probe.restype = c.c_int
    if probe() != 2:
        raise InputError('molecular GS import protocol2 required')
    layout = tuple(backend.decomposition)
    if layout[0] != 1 or layout[1] > states:
        raise InputError('molecular GS import requires k=1 and at most one orbital rank per state')


def _molecular_vv10(lib, name):
    probe = getattr(lib, 'sp_gs_molecular_vv10', None)
    if probe is None:
        raise InputError('molecular VV10 support is unavailable')
    probe.argtypes = [c.c_char_p, c.POINTER(c.c_double)]
    probe.restype = c.c_int
    values = (c.c_double * 5)()
    if probe(name.encode('ascii'), values) or not all(map(math.isfinite, values)):
        raise InputError('unsupported molecular VV10 functional or coefficients')
    omega, short, long, b, c_nlc = values
    if min(omega, b, c_nlc) <= 0 or not 0 <= short < long <= 1:
        raise InputError('invalid molecular VV10 coefficients')
    return tuple(values)


def _libxc_cam(lib, name):
    probe = getattr(lib, 'sp_gs_libxc_cam', None)
    if probe is None:
        raise InputError('Libxc range-separated hybrid support is unavailable')
    probe.argtypes = [c.c_char_p, c.POINTER(c.c_double)]
    probe.restype = c.c_int
    values = (c.c_double * 3)()
    status = probe(name.encode('ascii'), values)
    omega, short, long = values
    if status not in (0, 2) or not math.isfinite(omega) or not omega > 0 or not 0 <= short < long <= 1:
        raise InputError(f'{name} is unavailable or not a supported long-range corrected hybrid GGA')
    # The legacy ABI returns 0 for erf and 1 for rejection.
    result = dict(omega=omega, short_range=short, long_range=long)
    if status == 2:
        result['kernel'] = 'yukawa'
    return result


def _libxc_global_fraction(lib, name):
    probe = getattr(lib, 'sp_gs_libxc_global_fraction', None)
    if probe is None:
        raise InputError('a Libxc global hybrid capable GS library is required')
    probe.argtypes = [c.c_char_p]
    probe.restype = c.c_double
    fraction = probe(name.encode('ascii'))
    if not 0 < fraction <= 1:
        raise InputError(f'{name} is unavailable or not a supported 3D global hybrid GGA '
                         'with energy and first derivatives in this Libxc')
    return fraction


def _libxc_hybrid_parameters(lib, name):
    """Classify a Libxc hybrid without hiding a missing library entry point."""
    has_global = getattr(lib, 'sp_gs_libxc_global_fraction', None) is not None
    has_cam = getattr(lib, 'sp_gs_libxc_cam', None) is not None
    if not (has_global or has_cam):
        raise InputError('this GS library does not expose Libxc hybrid support')
    if has_global:
        try:
            return ('global', _libxc_global_fraction(lib, name))
        except InputError:
            if not has_cam:
                raise InputError(f'{name} is not a supported global hybrid GGA and this GS library '
                                 'does not expose Libxc range-separated hybrid support') from None
    parameters = _libxc_cam(lib, name)
    return (parameters.get('kernel', 'erf'), parameters)


def _pbe0_compute_api(lib,backend,calculation):
    """Require an explicit implementation, never infer PBE0 from HSE support."""
    if not getattr(backend,'_fast_hse',False):
        raise InputError('PBE0 requires the declared hybrid calculation library')
    probe=getattr(lib,'sp_gs_soc_pbe0_protocol' if calculation.spin_orbit else 'sp_gs_pbe0_protocol',None)
    if probe is None:raise InputError('PBE0 requires a calculation library with PBE0 GS support')
    probe.argtypes=[];probe.restype=c.c_int
    version = probe()
    if calculation.spin_orbit:
        if version not in (1,2):
            raise InputError('unsupported SOC PBE0 GS protocol')
        cell = calculation.cell
        if version == 1 and (not np.array_equal(cell,np.diag(np.diag(cell))) or np.any(np.diag(cell)<=0)):
            raise InputError('general-cell SOC hybrids require GS protocol 2')
    elif version != 1:
        raise InputError('unsupported PBE0 GS protocol')
    if (tuple(backend.decomposition[1:])!=(1,1,1,1) or math.prod(calculation.kmesh)<=1
            or backend.decomposition[0]>math.prod(calculation.kmesh) or calculation.symmetry is not None
            or calculation.electronic_temperature is not None or calculation.electronic_temperature_k is not None):
        raise InputError('PBE0 GS currently requires a full multi-k mesh, k-only MPI and zero-temperature occupations')


def _configure_scf(lib):
    from .api import _bind_gs_operations, _GS_SCF
    _bind_gs_operations(lib,tuple('sp_gs_'+name for name in _GS_SCF))
    if lib.sp_gs_scf_protocol()!=1:raise InputError('unsupported active SCF protocol')


def _scf_disk_api(lib):
    probe=getattr(lib,'sp_gs_scf_disk_protocol',None)
    if probe is None:raise InputError('SCF disk restart requires a matching explicitly built runtime')
    probe.argtypes=[];probe.restype=c.c_int
    if probe()!=1:raise InputError('unsupported SCF disk protocol')
    if _scf_candidate_function(lib) is None:raise InputError('SCF disk restart requires protected publication support')
    from .api import _bind_gs_operations
    _bind_gs_operations(lib,('sp_gs_scf_bootstrap','sp_gs_scf_disk'))
    return lib.sp_gs_scf_disk


def _scf_k_repartition_api(lib,*,hse=False,pbe0=False):
    probe=getattr(lib,'sp_gs_scf_k_repartition_protocol',None)
    if probe is None:raise InputError('k-only SCF repartition requires a matching explicitly built runtime')
    probe.argtypes=[];probe.restype=c.c_int
    version=probe()
    if pbe0 and version<3:
        raise InputError('PBE0 k repartition requires protocol3')
    if version not in (1,2,3) or (hse and version<2):
        raise InputError('fast HSE k repartition requires protocol2' if hse else 'unsupported SCF k repartition protocol')
    fn=lib.sp_gs_scf_k_repartition
    from .api import _bind_gs_operations
    _bind_gs_operations(lib,('sp_gs_scf_k_repartition',))
    return fn


def _scf_o_repartition_api(lib,*,hse=False):
    probe=getattr(lib,'sp_gs_scf_o_repartition_protocol',None)
    if probe is None:raise InputError('orbital-only SCF repartition requires a matching explicitly built runtime')
    probe.argtypes=[];probe.restype=c.c_int
    version=probe()
    if version not in (1,2) or (hse and version<2):
        raise InputError('fast HSE orbital repartition requires protocol2' if hse else 'unsupported SCF orbital repartition protocol')
    fn=lib.sp_gs_scf_o_repartition
    from .api import _bind_gs_operations
    _bind_gs_operations(lib,('sp_gs_scf_o_repartition',))
    return fn


def _scf_r_repartition_api(lib,*,hse=False):
    probe=getattr(lib,'sp_gs_scf_r_repartition_protocol',None)
    if probe is None:raise InputError('spatial SCF repartition requires a matching explicitly built runtime')
    probe.argtypes=[];probe.restype=c.c_int
    version=probe()
    if version not in (1,2) or (hse and version<2):
        raise InputError('fast HSE spatial repartition requires protocol2' if hse else 'unsupported SCF spatial repartition protocol')
    fn=lib.sp_gs_scf_r_repartition
    from .api import _bind_gs_operations
    _bind_gs_operations(lib,('sp_gs_scf_r_repartition',))
    return fn


def _scf_m_repartition_api(lib,*,hse=False,kspace=False):
    probe=getattr(lib,'sp_gs_scf_m_repartition_protocol',None)
    if probe is None:raise InputError('mixed SCF repartition requires a matching explicitly built runtime')
    probe.argtypes=[];probe.restype=c.c_int
    version=probe()
    if version not in (1,2,3) or (hse and version<2) or (kspace and version<3):raise InputError('unsupported SCF mixed repartition protocol')
    fn=lib.sp_gs_scf_m_repartition
    from .api import _bind_gs_operations
    _bind_gs_operations(lib,('sp_gs_scf_m_repartition',))
    return fn


def _scf_repartition_kind(old,new):
    if old[1:]==[1,1,1,1] and tuple(new[1:])==(1,1,1,1):return 'k'
    if old[0]==1 and old[2:]==[1,1,1] and new[0]==1 and tuple(new[2:])==(1,1,1):return 'o'
    if old[:2]==[1,1] and tuple(new[:2])==(1,1):return 'r'
    return 'm'


def _scf_saved_boxes(entry,mixed=False):
    box=entry.get('grid_bounds')
    if mixed and isinstance(box,list):box=box+[entry.get('orbital_bounds'),entry.get('k_bounds')]
    if (not isinstance(box,list) or len(box)!=(5 if mixed else 3) or any(not isinstance(pair,list) or len(pair)!=2
            or any(type(v) is not int or not 1<=v<2**31 for v in pair) or pair[1]<pair[0] for pair in box)):
        raise InputError('SCF repartition requires valid saved grid_bounds and orbital/k bounds')
    return box


def _scf_k_input(text,decomposition):
    # Only the generated parallel block may differ. Every physical/input byte in
    # other groups is retained; do not ignore arbitrary parallel algorithm flags.
    import re
    from .bands import _input_groups,_scalar
    groups=_input_groups(text)
    body=groups.pop('parallel','')
    match=re.fullmatch(r'\s*nproc_k\s*=\s*(\d+)\s*,\s*nproc_ob\s*=\s*(\d+)\s*,\s*nproc_rgrid\s*=\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*',body,re.I)
    if match is None or tuple(map(int,match.groups()))!=tuple(decomposition):
        raise InputError('SCF repartition requires an explicit matching parallel block')
    if _scalar(groups.get('functional',''),'xc','').lower() not in ('pz','libxc_pz','libxc_pbe','hse06','pbe0','b3lyp','b3lyp3','b3lyp5'):
        raise InputError('SCF k repartition requires a supported ordinary or hybrid profile')
    return groups


def _scf_version_catalog():
    return json.loads(Path(__file__).with_name('scf_compatibility.json').read_text(encoding='utf-8'))


def _scf_codec_digest(hashes):
    catalog=_scf_version_catalog()
    files=catalog['codec_sources']
    if not all(name in hashes for name in files):return None
    return hashlib.sha256(json.dumps([catalog['codec_schema'],
        {name:hashes[name] for name in files}],sort_keys=True).encode()).hexdigest()


def _scf_contract_mismatch(saved,current,mode):
    if not isinstance(saved,dict) or current is None:return ['runtime_contract'],None
    if saved.get('schema')!='salmonpy.scf-rebuild/2' or current.get('schema')!='salmonpy.scf-rebuild/2':return ['schema'],None
    if any(record.get('codec_sha256') is None or type(record.get('state_revision')) is not int for record in (saved,current)):
        return ['codec_sha256/state_revision'],None
    fields=('stream_sha256','platform','machine')
    mismatch=[name for name in fields if saved.get(name)!=current.get(name)]
    if saved.get('codec_sha256') is not None and current.get('codec_sha256') is not None and saved['codec_sha256']!=current['codec_sha256']:
        mismatch.append('codec_sha256')
    if saved.get('state_revision') is not None and current.get('state_revision') is not None and saved['state_revision']!=current['state_revision']:
        mismatch.append('state_revision')
    if saved.get('source_sha256')==current.get('source_sha256'):return mismatch,None
    if mode!='declared':return mismatch+['source_sha256'],None
    entries=_scf_version_catalog()['transitions']
    selected=[x for x in entries if x.get('from_source_sha256')==saved.get('source_sha256')
              and x.get('to_source_sha256')==current.get('source_sha256')]
    if len(selected)!=1:return mismatch+['compatibility_declaration'],None
    entry=selected[0];codec=entry.get('codec_sha256')
    if not isinstance(codec,str) or len(codec)!=64 or current.get('codec_sha256')!=codec:
        mismatch.append('codec_sha256')
    if saved.get('codec_sha256') is not None and saved['codec_sha256']!=codec:mismatch.append('saved_codec_sha256')
    revision=entry.get('state_revision')
    if type(revision) is not int or current.get('state_revision')!=revision:mismatch.append('state_revision')
    old_revision=saved.get('state_revision')
    if old_revision!=revision:
        mismatch.append('saved_state_revision')
    if not entry.get('id') or not entry.get('validation'):mismatch.append('compatibility_evidence')
    return mismatch,entry.get('id') if not mismatch else None


def _scf_runtime_contract(session):
    source=getattr(session.backend,'_scf_source_digest',None)
    if source is None:return None
    probe=getattr(session.lib,'sp_gs_scf_format_protocol',None)
    if probe is None:return None
    probe.argtypes=[];probe.restype=c.c_int
    if probe()!=1:return None
    fn=session.lib.sp_gs_scf_format_signature
    from .api import _bind_gs_operations
    _bind_gs_operations(session.lib,('sp_gs_scf_format_signature',))
    kinds=np.zeros(8,dtype=np.int32);payload=np.zeros(128,dtype=np.int8)
    if fn(kinds.ctypes.data,payload.ctypes.data)!=0:raise InputError('native SCF stream representation unavailable')
    abi=hashlib.sha256(json.dumps(kinds.tolist()).encode()+payload.tobytes()).hexdigest()
    codec=getattr(session.backend,'_scf_codec_digest',None)
    revision=getattr(session.lib,'sp_gs_scf_state_revision',None)
    if codec is None or revision is None:return None
    revision.argtypes=[];revision.restype=c.c_int
    contract={'schema':'salmonpy.scf-rebuild/2','source_sha256':source,
              'stream_sha256':abi,'platform':sys.platform,'machine':platform.machine(),
              'codec_sha256':codec,'state_revision':revision()}
    return contract


def _scf_disk_manifest(directory,session,text,assets,material_id,*,repartition=False,compatible_runtime=False):
    directory=Path(directory).expanduser().resolve()
    record=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    expected={'schema':'salmonpy.native-scf-disk/1','runtime_sha256':session.backend.sha256,
              'decomposition':list(session.backend.decomposition),'ranks':session.comm.size,
              'input_text':text,'material_id':material_id,
              'assets':{name:hashlib.sha256(data).hexdigest() for name,data in assets}}
    migrating=repartition and (record.get('ranks')!=session.comm.size or record.get('decomposition')!=list(session.backend.decomposition))
    for key,value in expected.items():
        if migrating and key in ('decomposition','ranks','input_text'):continue
        if key=='runtime_sha256' and record.get(key)!=value and compatible_runtime:
            contract=_scf_runtime_contract(session)
            mismatch,declaration=_scf_contract_mismatch(record.get('runtime_contract'),contract,compatible_runtime)
            if mismatch:
                raise InputError('SCF rebuild requires matching recorded source, stream representation and platform; mismatched: '+','.join(mismatch))
            if declaration is not None:record['accepted_compatibility_declaration']=declaration
            continue
        if record.get(key)!=value:raise InputError('SCF disk checkpoint incompatible: '+key)
    old_size=record.get('ranks')
    if type(old_size) is not int or not 1<=old_size<2**31:raise InputError('invalid SCF saved rank count')
    if migrating:
        old_decomposition=record.get('decomposition')
        orbital=(old_decomposition==[1,old_size,1,1,1] and tuple(session.backend.decomposition)==(1,session.comm.size,1,1,1))
        k_only=(old_decomposition==[old_size,1,1,1,1] and tuple(session.backend.decomposition)==(session.comm.size,1,1,1,1))
        spatial=(isinstance(old_decomposition,list) and len(old_decomposition)==5
                 and old_decomposition[:2]==[1,1] and math.prod(old_decomposition[2:])==old_size
                 and session.backend.decomposition[:2]==(1,1)
                 and math.prod(session.backend.decomposition[2:])==session.comm.size)
        kspace=getattr(session.backend,"hse_kspace",False)
        mixed=kspace or not (orbital or k_only or spatial)
        if kspace:orbital=k_only=spatial=False
        if (not isinstance(old_decomposition,list) or len(old_decomposition)!=5
                or any(type(v) is not int or v<1 for v in old_decomposition)
                or math.prod(old_decomposition)!=old_size):
            raise InputError('invalid saved MPI decomposition')
        new_groups=_scf_k_input(text,session.backend.decomposition)
        if _scf_k_input(record['input_text'],old_decomposition)!=new_groups:
            raise InputError('SCF repartition physical inputs differ')
        from .bands import _scalar
        functional=_scalar(new_groups['functional'],'xc','').lower()
        hse=functional=='hse06'
        pbe0=functional=='pbe0'
        if pbe0 and not k_only:
            raise InputError('PBE0 SCF repartition currently requires k-only MPI')
        if mixed:
            if hse and not kspace and (old_decomposition[0]!=1 or session.backend.decomposition[0]!=1):
                raise InputError('mixed HSE SCF repartition requires Gamma k groups')
            _scf_m_repartition_api(session.lib,hse=hse,kspace=kspace)
        elif spatial:
            _scf_r_repartition_api(session.lib,hse=hse)
        elif orbital:
            _scf_o_repartition_api(session.lib,hse=hse)
        else:_scf_k_repartition_api(session.lib,hse=hse,pbe0=pbe0)
    files=record.get('files')
    if not isinstance(files,list) or len(files)!=old_size:raise InputError('SCF checkpoint rank files missing')
    for rank,entry in enumerate(files):
        if entry.get('name')!=f'rank-{rank:08d}.bin':raise InputError('invalid SCF rank filename')
    if migrating:
        if spatial or mixed:
            boxes=[_scf_saved_boxes(entry,mixed) for entry in files]
            for i,box in enumerate(boxes):
                if any(all(max(x[0],y[0])<=min(x[1],y[1]) for x,y in zip(box,other)) for other in boxes[:i]):
                    raise InputError('SCF saved spatial domains overlap')
            extent=[max(box[i][1] for box in boxes) for i in range(5 if mixed else 3)]
            if sum(math.prod(hi-lo+1 for lo,hi in box) for box in boxes)!=math.prod(extent):
                raise InputError('SCF saved spatial domains have gaps')
        else:
            bounds=[]
            for entry in files:
                pair=entry.get('orbital_bounds' if orbital else 'k_bounds')
                if not isinstance(pair,list) or len(pair)!=2 or any(type(v) is not int or not 1<=v<2**31 for v in pair) or pair[1]<pair[0]:
                    raise InputError('SCF repartition requires valid saved global orbital/k bounds')
                bounds.append(pair)
            ordered=sorted(bounds)
            if ordered[0][0]!=1 or any(b[0]!=a[1]+1 for a,b in zip(ordered,ordered[1:])):
                raise InputError('SCF saved orbital/k ranges overlap or have gaps')
            if session.comm.size>ordered[-1][1]:
                raise InputError('more orbital ranks than saved bands; choose fewer ranks' if orbital else 'more k ranks than saved k points; choose fewer k ranks')
        selected=[entry for index,entry in enumerate(files) if index%session.comm.size==session.comm.rank]
    else:selected=[files[session.comm.rank]]
    for entry in selected:
        path=directory/entry['name']
        digest=_hash(path)
        if path.stat().st_size!=entry['bytes'] or digest!=entry['sha256']:
            raise InputError('SCF checkpoint rank file checksum mismatch')
    return directory,record


class NativeSCFSnapshot:
    """Collective native in-memory numerical snapshot, tied to its live GS owner."""
    def __init__(self,owner,token):
        self._owner=owner;self._token=token;self.closed=False
    def close(self):
        if not self._owner.closed:
            self._owner._live()
            candidate=getattr(self._owner,'_restore_candidate',None)
            owns_candidate=candidate is not None and candidate.snapshot is self
            selection=(self._owner._token,self._token,self.closed,owns_candidate)
            _agree(self._owner.session.comm,'SCF snapshot close selections differ' if any(
                v!=selection for v in self._owner.session.comm.allgather(selection)) else None)
            if self.closed:return
            if owns_candidate:candidate.close()
            self._owner.session._check(self._owner.session.lib.sp_gs_scf_snapshot_close(
                self._owner._token,self._token))
        self.closed=True
    def __reduce__(self):
        raise TypeError('native SCF snapshots are live in-memory tokens, not portable files')
    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def _scf_candidate_function(lib):
    probe=getattr(lib,'sp_gs_scf_candidate_protocol',None)
    if probe is None:return None  # old runtimes retain direct execution
    probe.argtypes=[];probe.restype=c.c_int
    if probe()!=1:raise InputError('unsupported native SCF candidate protocol')
    fn=lib.sp_gs_scf_candidate
    from .api import _bind_gs_operations
    _bind_gs_operations(lib,('sp_gs_scf_candidate',))
    return fn


class _SCFRestoreCandidate:
    """Detached native numerical payload; publish only after the host ready vote.

    The original owner/resources stay live and reserved. Memory or authenticated
    disk input supplies the numerical payload; this is not a second runnable solver. Allocation/process failures during
    native publication are outside handled staging-error recovery.
    """
    def __init__(self,state,snapshot,fn,*,directory=None):
        self.state=state;self.snapshot=snapshot;self.fn=fn;self.directory=directory
        self.ready=False;self.reserved=False;self.finished=False

    def stage(self):
        self.state._scf_ready()
        error=None
        if self.ready or self.finished:error='SCF candidate already staged or retired'
        if getattr(self.state,'_restore_candidate',None) is not None:error='SCF owner already reserved'
        if self.snapshot is not None and self.snapshot.closed:error='SCF candidate snapshot closed before staging'
        _agree(self.state.session.comm,error)
        path=None;error=None
        if self.directory is not None:
            try:
                root,_=_scf_disk_manifest(self.directory,self.state.session,self.state._input_text,
                                          self.state._assets,self.state.material_id)
                path=root/f'rank-{self.state.session.comm.rank:08d}.bin'
            except Exception as exc:error=str(exc)
            _agree(self.state.session.comm,error)
        self.state._restore_candidate=self;self.reserved=True
        if path is None:code=self.fn(self.state._token,self.snapshot._token,2)
        else:code=self.state.session.lib.sp_gs_scf_disk(self.state._token,os.fsencode(path),2)
        if code:
            # Candidate1 errors are admitted before allocation. Never discard a
            # pre-existing raw-C reservation that this failed call did not own.
            self.reserved=False;self.state._restore_candidate=None
        self.state.session._check(code)
        self.ready=True
        return self

    def discard(self):
        if self.finished or not self.reserved:return
        self.state._scf_ready()
        self.state.session._check(self.fn(self.state._token,0,4))
        self.finished=True;self.state._restore_candidate=None

    def publish(self):
        self.state._scf_ready()
        _agree(self.state.session.comm,None if self.ready and not self.finished
            else 'prepared live SCF candidate required')
        self.state.session._check(self.fn(self.state._token,0,3))
        self.finished=True;self.state._restore_candidate=None
        self.state._metadata_converged=self.state.info.converged
        return self.state

    def close(self):
        self.discard()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()

    def __reduce__(self):
        raise TypeError('native SCF candidates are rank-local live resources')


@dataclass(frozen=True)
class NativeGSInfo:
    energy_hartree: float | None
    residual: float | None
    tolerance: float | None
    iterations: int
    converged: bool | None
    atoms: int
    bands: int


@dataclass(frozen=True)
class NativeGSArray:
    values: np.ndarray
    lower_indices: tuple
    quantity: str
    unit: str


def _molecular_work_bytes(grid, states, layout):
    # Planning estimate only: doubled-grid FFT slabs, redistribution buffers,
    # SCF fields, full orbital tiles and halo-padded local wavefunctions.
    _, orbitals, *parts = layout
    local = [n // d for n, d in zip(grid, parts)]
    points = math.prod(local)
    columns = (states + orbitals - 1) // orbitals
    return (points * (1536 + 32 * states) +
            math.prod(n + 8 for n in local) * 16 * 12 * columns +
            128 * states ** 2)


def _molecular_layout(grid, states, ranks, budget):
    def divisors(n):
        small = [i for i in range(1, math.isqrt(n)+1) if n % i == 0]
        return sorted(set(small + [n // i for i in small]))

    for orbital in reversed(divisors(ranks)):
        if orbital > states:
            continue
        space = ranks // orbital
        choices = []
        for x in divisors(space):
            for y in divisors(space // x):
                parts = (x, y, space // (x*y))
                layout = (1, orbital, *parts)
                if space > 1:
                    try:
                        _molecular_grid(grid, parts)
                    except InputError:
                        continue
                size = _molecular_work_bytes(grid, states, layout)
                if size <= budget:
                    choices.append((size, -x, -y, layout))
        if choices:
            return min(choices)[-1]
    raise InputError('no compatible molecular MPI layout within estimated workspace budget')


class NativeGSBackend:
    @classmethod
    def for_molecule(cls, build_record, work_root, context, model, *,
                     decomposition=None, workspace_bytes_per_rank=None):
        """Collectively select a fresh scalar molecular SCF layout before attachment."""
        from .local_mpi import check_native
        comm = context.solver_comm
        error = layout = budget = None
        try:
            if decomposition is not None:
                layout = tuple(_integer(x, 'decomposition', 1, 2**31-1) for x in decomposition)
            else:
                if (model.boundary != 'isolated' or model.spin_orbit or
                        model.xc not in ('b3lyp','b3lyp3','b3lyp5','pbe0') or
                        model.electronic_temperature is not None or model.electronic_temperature_k is not None):
                    raise InputError('automatic molecular MPI requires scalar integer-occupation SCF')
                host = check_native(comm)
                capacity = host['memory_bytes']
                if sys.platform.startswith('linux'):
                    try:
                        cap = int(Path('/sys/fs/cgroup/memory.max').read_text(encoding='ascii'))
                        capacity = min(capacity or cap, cap)
                    except (ValueError, OSError):
                        pass
                if capacity and host['local_ranks']:
                    budget = capacity // (2 * host['local_ranks'])
                if workspace_bytes_per_rank is not None:
                    limit = _integer(workspace_bytes_per_rank, 'workspace bytes', 1, 2**63-1)
                    budget = min(budget or limit, limit)
                if not budget:
                    raise InputError('supply a molecular workspace budget per rank')
        except Exception as exc:
            error = str(exc)
        _agree(comm, error)
        plans = comm.allgather((layout, budget, model.grid, model.states))
        if any((l, g, s) != (layout, model.grid, model.states) for l, _, g, s in plans):
            raise InputError('molecular layout inputs differ across ranks')
        if layout is None:
            layout = _molecular_layout(model.grid, model.states, comm.size, min(p[1] for p in plans))
        return cls(build_record, work_root, decomposition=layout)

    def __init__(self,build_record,work_root,*,decomposition=(1,1,1,1,1),hse_orbital=False,hse_spatial=False,hse_kspace=False):
        record=json.loads(Path(build_record).read_text(encoding='utf-8'))
        self._ordinary_rt=type(record.get('ordinary_rt_abi')) is int and record['ordinary_rt_abi']==1
        self._fast=record.get('schema')=='salmonpy.fast-hse-mpi/1' or record.get('source_profile')=='fast-pr'
        if self._fast:
            abi=record.get('gs_abi')
            if (not isinstance(abi,dict) or type(abi.get('protocol')) is not int or abi['protocol']!=1
                    or not isinstance(abi.get('modes'),list) or 'import' not in abi['modes']
                    or not isinstance(abi.get('arrays'),list)
                    or not all(q in abi['arrays'] for q in ('density','occupations','orbitals'))):
                raise InputError('explicit fast GS import ABI declaration required')
        elif record.get('schema')!='salmonpy.embedded-tddft/1':
            raise InputError('verified embedded or declared fast GS build record required')
        hashes=record.get('source_hashes')
        self._scf_source_digest=None;self._scf_codec_digest=None
        if isinstance(hashes,dict) and hashes and all(isinstance(k,str) and isinstance(v,str) and len(v)==64 for k,v in hashes.items()):
            self._scf_source_digest=hashlib.sha256(json.dumps(
                [record.get('schema'),hashes,record.get('adapter_hashes',{})],sort_keys=True).encode()).hexdigest()
        if isinstance(hashes,dict):self._scf_codec_digest=_scf_codec_digest(hashes)
        self._fast_hse=record.get('schema')=='salmonpy.fast-hse-mpi/1'
        self._supports_compute=not self._fast or 'run' in record.get('gs_abi',{}).get('modes',[])
        if type(hse_orbital) is not bool or (hse_orbital and not self._fast_hse):
            raise InputError('hse_orbital must be a boolean for a fast-PR HSE runtime')
        self._hse_orbital=hse_orbital
        if type(hse_spatial) is not bool or (hse_spatial and not self._fast_hse) or (hse_spatial and hse_orbital):
            raise InputError('hse_spatial requires a fast-PR HSE runtime and excludes hse_orbital')
        self._hse_spatial=hse_spatial
        if type(hse_kspace) is not bool or (hse_kspace and (not self._fast_hse or hse_spatial or hse_orbital)):
            raise InputError('hse_kspace requires a fast-PR HSE runtime and a separate explicit profile')
        self._hse_kspace=hse_kspace
        from ._gs_archive import record_profile
        self._io_profile=record_profile(record)
        self._library=Path(record['library']).resolve();self._sha256=record['sha256']
        if _hash(self.library)!=self.sha256:raise InputError('native library checksum mismatch')
        self._work_root=Path(work_root).expanduser().resolve()
        if not self.work_root.is_dir():raise InputError('existing shared work root required')
        self._decomposition=tuple(_integer(v,'decomposition',1,2**31-1) for v in decomposition)
        if len(self.decomposition)!=5:raise InputError('five decomposition values required')

    @property
    def hse_kspace(self):return self._hse_kspace
    @property
    def hse_spatial(self):return self._hse_spatial
    @property
    def hse_orbital(self):return self._hse_orbital
    @property
    def library(self):return self._library
    @property
    def sha256(self):return self._sha256
    @property
    def work_root(self):return self._work_root
    @property
    def decomposition(self):return self._decomposition

    def run_archive(self, comm, calculation, directory, *, scf=None, material_id='material'):
        """Collective single-material GS on a dedicated communicator, then GS/2 export.

        Call on every rank. Return (info, archive) after cleanup. Only rank zero
        receives the archive. No downstream adoption or time propagation.
        """
        error = None
        target = None
        try:
            target = str(Path(directory).expanduser().absolute())
            if Path(target).exists() or Path(target).is_symlink():
                error = 'GS/2 destination already exists'
        except (TypeError, ValueError, OSError, RuntimeError) as exc:
            error = str(exc)
        paths = comm.allgather((target, error))
        if any(item != (target, None) for item in paths):
            raise InputError('GS/2 requires one common new destination: ' + str(paths[:2]))
        with self.open(material_context(comm)) as session:
            with session.run(calculation, scf=scf, material_id=material_id, save_restart=False) as state:
                info = state.info
                _agree(comm, None if info.converged else 'SCF not converged')
                return info, state.export_archive(directory)

    def open(self,context):
        from . import embedded_tddft
        from .distributed import NativeParallelContext
        comm=context.solver_comm;error=None
        try:
            if embedded_tddft._used:raise InputError('one electronic native attachment lifetime per process')
            if threading.current_thread() is not threading.main_thread():raise InputError('main thread required')
            if math.prod(self.decomposition)!=comm.size:raise InputError('decomposition must match subgroup size')
            from .local_mpi import check_native
            check_native(comm)
            if _hash(self.library)!=self.sha256:raise InputError('native library changed')
            lib=c.CDLL(str(self.library));_configure(lib)
        except Exception as exc:error=str(exc)
        _agree(comm,error)
        descriptor=(self.sha256,str(self.work_root),self.decomposition)
        _agree(comm,'backend parameters differ' if any(v!=descriptor for v in comm.allgather(descriptor)) else None)
        owner=context if hasattr(context,'closed') and hasattr(context,'_dependents') else SimpleNamespace(
            solver_comm=comm,closed=False,_dependents=0)
        native=NativeParallelContext(owner,self.library,self.sha256)
        embedded_tddft._used=True
        return NativeGSSession(self,native,lib)


class NativeGSSession:
    def __init__(self,backend,native,lib):
        self.backend=backend;self._native=native;self.lib=lib;self.closed=False;self._states={};self._td_registry=None
    @property
    def comm(self):return self._native.context.solver_comm
    def _live(self):
        self._native._live()
        if self.closed:raise InputError('GS session is closed')
    def libxc_global_hybrids(self):
        """Return supported global GGA names and exact-exchange fractions, locally."""
        return self._libxc_hybrids(_libxc_global_fraction, 'sp_gs_libxc_global_fraction')

    def libxc_range_separated_hybrids(self):
        """Return omega (bohr^-1), HF fractions and kernel (defaults to erf)."""
        return self._libxc_hybrids(_libxc_cam, 'sp_gs_libxc_cam')

    def _libxc_hybrids(self, query, symbol):
        self._live()
        try:
            count = self.lib.xc_number_of_functionals
            width = self.lib.xc_maximum_name_length
            names = self.lib.xc_available_functional_names
            getattr(self.lib, symbol)
        except AttributeError as exc:
            raise InputError('this GS library does not expose Libxc hybrid enumeration') from exc
        count.argtypes = width.argtypes = []
        count.restype = width.restype = c.c_int
        names.argtypes = [c.POINTER(c.c_char_p)]
        names.restype = None
        buffers = [c.create_string_buffer(width()+1) for _ in range(count())]
        pointers = (c.c_char_p * len(buffers))(*(c.cast(b,c.c_char_p) for b in buffers))
        names(pointers)
        result = {}
        for b in buffers:
            key = b.value.decode('ascii').lower()
            if not key.startswith('hyb_gga_xc_') or len(key)>63:
                continue
            try:
                result[key] = query(self.lib, key)
            except InputError:
                continue
        return result

    def _call(self,work,fn,*args):
        from ._native_group import _directory_call
        self._native._live()
        return _directory_call(self.lib,self._native.context.solver_comm,work,fn,*args)

    def _check(self,code):
        codes=self.comm.allgather(code)
        if any(codes):raise RuntimeFailure('retained GS native call failed: '+str(codes))

    def _gs_call(self,work,fn,*args):
        boundary=None
        if getattr(self.backend,'_fast',False) and self._td_registry is not None:
            if self.backend._ordinary_rt:
                pause=self.lib.sp_tddft_park_for_gs;pause.argtypes=[];pause.restype=c.c_int
                resume=self.lib.sp_tddft_resume_after_gs;resume.argtypes=[];resume.restype=None
                self._check(pause())
                boundary=lambda mode: (resume() or 0)
            else:
                boundary=self.lib.sp_fast_hse_gs_boundary
                self._check(boundary(0))
        try:
            return self._call(work,fn,*args)
        finally:
            if boundary is not None:self._check(boundary(1))

    def run(self,calculation,*,scf=None,material_id='material',steps=None,restart=None,repartition=False,compatible_runtime=False,allow_unconverged=False,initial_guess=None,save_restart=True):
        from .dft import DFT,SCFSettings,_restart_output_text
        from .config import _identifier
        self._live();error=None;array_guess=False;reader=None;reader_failures=[]
        try:
            if not getattr(self.backend,'_supports_compute',not getattr(self.backend,'_fast',False)):
                raise InputError('this fast GS profile imports existing states; a declared compute-capable runtime is required')
            if not isinstance(calculation,DFT):raise InputTypeError('immutable DFT calculation required')
            if calculation.boundary == 'isolated' and calculation.spin_orbit:
                raise InputError('molecular SOC hybrids are development-only and unavailable in this release')
            hybrid_parameters = None
            if calculation.xc.startswith('hyb_gga_xc_'):
                if calculation.xc in ('hyb_gga_xc_lc_vv10', 'hyb_gga_xc_wb97x_v'):
                    if calculation.boundary != 'isolated' or not calculation.spin_orbit:
                        raise InputError('VV10 requires molecular SOC')
                    hybrid_parameters = ('vv10', _molecular_vv10(self.lib, calculation.xc))
                else:
                    hybrid_parameters = _libxc_hybrid_parameters(self.lib, calculation.xc)
                if any(v is not None for v in (steps, restart, initial_guess)):
                    raise InputError('Libxc hybrids require a fresh uninterrupted SCF')
                if calculation.boundary == 'isolated':
                    _molecular_compute_api(self.lib, self.backend, 'pbe0', calculation.spin_orbit)
                    # The range-separated and VV10 molecular kernels have no distributed path.
                    if hybrid_parameters[0] != 'global' and tuple(self.backend.decomposition) != (1, 1, 1, 1, 1):
                        raise InputError('range-separated or VV10 molecular hybrids run on one full-grid rank')
                else:
                    _pbe0_compute_api(self.lib, self.backend, calculation)
            elif calculation.boundary == 'isolated':
                _molecular_compute_api(self.lib, self.backend, calculation.xc, calculation.spin_orbit)
                if (calculation.spin_orbit or calculation.xc == 'pbe0') and any(v is not None for v in (steps, restart, initial_guess)):
                    raise InputError('molecular SOC or PBE0 requires a fresh uninterrupted SCF without an initial guess')
            elif calculation.xc=='pbe0':
                _pbe0_compute_api(self.lib,self.backend,calculation)
                if calculation.spin_orbit and (steps is not None or restart is not None):
                    raise InputError('periodic SOC PBE0 requires a fresh uninterrupted SCF')
                if initial_guess is not None:
                    raise InputError('PBE0 SCF initial-guess transfer is not connected yet')
            if calculation.xc=='hse06':
                if not getattr(self.backend,'_fast_hse',False):
                    raise InputError('HSE06 GS requires a declared fast-PR HSE runtime')
                spatial_profile=getattr(self.backend,'hse_spatial',False)
                if getattr(self.backend,'hse_kspace',False):
                    probe=getattr(self.lib,'sp_gs_hse_kspace_protocol',None)
                    if probe is None:raise InputError('multi-k spatial HSE needs a matching explicit runtime')
                    probe.argtypes=[];probe.restype=c.c_int
                    version=probe()
                    if (version not in (1,2,3) or (self.backend.decomposition[1]!=1 and version<3)
                            or self.backend.decomposition[1]>calculation.states or math.prod(calculation.kmesh)<=1
                            or (calculation.symmetry is not None and version<2) or calculation.electrons!=2*calculation.states):
                        raise InputError('multi-k spatial HSE requires full mesh, occupied spin pairs and no orbital split')
                elif spatial_profile or getattr(self.backend,'hse_orbital',False) or self.backend.decomposition!=(self.comm.size,1,1,1,1):
                    name='sp_gs_hse_spatial_protocol' if spatial_profile else 'sp_gs_hse_orbital_protocol'
                    probe=getattr(self.lib,name,None)
                    if probe is None:raise InputError('fast HSE GS requires k-only MPI or a matching explicitly selected Gamma runtime')
                    probe.argtypes=[];probe.restype=c.c_int
                    version=probe()
                    valid_layout=(self.backend.decomposition[0]==1 and (version>=2 or self.backend.decomposition[1]==1)) if spatial_profile else self.backend.decomposition==(1,self.comm.size,1,1,1)
                    if (version not in (1,2) or not valid_layout
                            or (getattr(self.backend,'hse_orbital',False) and version<2)
                            or tuple(calculation.kmesh)!=(1,1,1) or calculation.symmetry is not None
                            or calculation.electrons!=2*calculation.states):
                        raise InputError('fast HSE GS requires k-only MPI or a Gamma orbital/spatial layout and a matching runtime')
            if (type(compatible_runtime) is not bool and not (type(compatible_runtime) is str and compatible_runtime=='declared')) or (compatible_runtime and restart is None):
                raise InputError("compatible_runtime requires restart and must be False, True or 'declared'")
            if type(repartition) is not bool or (repartition and restart is None):
                raise InputError('repartition is an explicit boolean option requiring restart')
            if initial_guess is not None:
                if restart is not None:raise InputError('initial_guess and exact SCF restart are distinct choices')
                from .gs_initial_guess import GSInitialGuess
                array_guess=isinstance(initial_guess,GSInitialGuess)
                if not array_guess and not isinstance(initial_guess,NativeGSState):raise InputTypeError('initial_guess requires NativeGSState or GSInitialGuess')
                if not array_guess and (initial_guess.session is not self or initial_guess.closed):raise InputError('initial_guess must be live in this GS session')
                source_model=initial_guess.model if array_guess else initial_guess.calculation
                if source_model is None:raise InputError('initial_guess requires explicit source model metadata')
                if calculation._restart_signature()!=source_model._restart_signature():
                    raise InputError('initial_guess requires matching physical model/layout; atomic positions may change')
                from .api import _bind_gs_operations
                if array_guess:
                    _bind_gs_operations(self.lib,('sp_gs_array_guess_protocol','sp_gs_create_from_arrays'))
                    if self.lib.sp_gs_array_guess_protocol()!=1:raise InputError('unsupported array guess protocol')
                    reader,reader_failures=initial_guess._callback()
                else:
                    _bind_gs_operations(self.lib,('sp_gs_guess_protocol','sp_gs_create_from_gs'))
                    if self.lib.sp_gs_guess_protocol()!=1:raise InputError('unsupported retained GS guess protocol')
            if restart is not None and steps is not None:
                raise InputError('restart loads the saved boundary; call continue_scf separately')
            if restart is not None:
                _configure_scf(self.lib);_scf_disk_api(self.lib)
            if steps is not None:
                steps=_integer(steps,'steps',1,2**31-2)
                if calculation.xc not in ('pz','libxc_pz','libxc_pbe','hse06','pbe0','b3lyp','b3lyp3','b3lyp5'):
                    raise InputError('active SCF requires a supported periodic or molecular calculation')
                _configure_scf(self.lib)
            from .dft import _review_option
            _review_option(allow_unconverged)
            scf=SCFSettings() if scf is None else scf
            _identifier(material_id,'material_id')
            text=_restart_output_text(calculation.input_text(scf),save_restart)
            if calculation.boundary == 'isolated':
                text = text.replace("write_gs_restart_data='all'", "write_gs_restart_data='no'")
            if calculation.xc=='hse06' and (getattr(self.backend,'hse_orbital',False) or getattr(self.backend,'hse_spatial',False)):
                text=text.replace('&functional',"&functional\n yn_hse_wannier='y',",1).replace("write_gs_restart_data='all'","write_gs_restart_data='no'")
            if calculation.xc=='hse06' and getattr(self.backend,'hse_kspace',False):
                text=text.replace("write_gs_restart_data='all'","write_gs_restart_data='no'")
            k,ob,x,y,z=self.backend.decomposition
            text=text.replace('&system',f'&parallel\n nproc_k={k},nproc_ob={ob},nproc_rgrid={x},{y},{z}\n/\n&system',1)
            from ._hybrid_preflight import audit
            assets=calculation.input_assets
            audit(text, layout=self.backend.decomposition, operations=dict(assets).get('sym.dat'))
            descriptor=(material_id,text,tuple((name,hashlib.sha256(data).hexdigest()) for name,data in assets))
            # A shared solver binary can resolve different Libxc builds on different nodes.
            if hybrid_parameters is not None:
                descriptor += (hybrid_parameters,)
            if array_guess:
                descriptor+=('array-guess',tuple(hashlib.sha256(value.tobytes()).hexdigest()
                    for value in (initial_guess.occupations,initial_guess.kpoints,initial_guess.weights)))
            elif initial_guess is not None:descriptor+=('retained-guess',initial_guess._token)
            else:descriptor+=('no-guess',)
            if calculation.symmetry is not None:descriptor+=(calculation.symmetry.sha256,)
            if restart is not None:
                restart,saved=_scf_disk_manifest(restart,self,text,assets,material_id,repartition=repartition,compatible_runtime=compatible_runtime)
                descriptor+=(str(restart),saved)
        except Exception as exc:error=str(exc)
        _agree(self.comm,error)
        _agree(self.comm,'DFT inputs/material IDs differ' if any(v!=(descriptor,steps,allow_unconverged) for v in self.comm.allgather((descriptor,steps,allow_unconverged))) else None)
        work=None;error=None
        if self.comm.rank==0:
            try:
                work=Path(tempfile.mkdtemp(prefix='gs-',dir=self.backend.work_root))
                (work/'gs.inp').write_text(text, encoding='utf-8')
                for name,data in assets:(work/name).write_bytes(data)
            except Exception as exc:error=str(exc)
        error=self.comm.bcast(error,root=0);work=self.comm.bcast(work,root=0)
        _agree(self.comm,error)
        error=None
        try:
            if not work.is_dir() or (work/'gs.inp').read_text(encoding='utf-8')!=text:
                raise InputError('GS work/input is not visible or differs on this rank')
            for name,data in assets:
                if (work/name).read_bytes()!=data:raise InputError('GS input asset differs on this rank: '+name)
            if calculation.symmetry is not None and calculation.xc=='hse06':
                from .fast_hse_mpi import _symmetry_preflight
                from ._hse_geometry import preflight
                from .bands import _input_groups
                operations=_symmetry_preflight(work/'sym.dat',calculation.symmetry.directions)
                preflight(work,_input_groups(text),operations)
        except Exception as exc:error=str(exc)
        _agree(self.comm,error)
        token=c.c_int64()
        if array_guess:
            code=self._gs_call(work,self.lib.sp_gs_create_from_arrays,b'gs.inp',0 if steps is None else steps,c.cast(reader,c.c_void_p),None,c.byref(token))
            _agree(self.comm,'; '.join(reader_failures) if reader_failures else None)
        elif initial_guess is not None:
            code=self._gs_call(work,self.lib.sp_gs_create_from_gs,b'gs.inp',initial_guess._token,0 if steps is None else steps,c.byref(token))
        elif restart is not None:
            code=self._gs_call(work,self.lib.sp_gs_scf_bootstrap,b'gs.inp',c.byref(token))
        elif steps is None:
            code=self._gs_call(work,self.lib.sp_gs_create,b'gs.inp',c.byref(token))
        else:
            code=self._gs_call(work,self.lib.sp_gs_start,b'gs.inp',steps,c.byref(token))
        self._check(code)
        state=NativeGSState(self,token.value,work,material_id,calculation)
        state._scf_controlled=steps is not None or restart is not None
        state._input_text=text;state._input_origin='computed'
        state._electrons=calculation.electrons
        state._assets=assets
        self._states[token.value]=state
        try:
            if restart is not None:
                fn=_scf_disk_api(self.lib)
                if repartition and saved['decomposition']!=list(self.backend.decomposition):
                    kind='m' if getattr(self.backend,'hse_kspace',False) else _scf_repartition_kind(saved['decomposition'],self.backend.decomposition)
                    if kind=='m':
                        bounds=np.asarray([_scf_saved_boxes(entry,True) for entry in saved['files']],dtype=np.int32)
                        migrate=_scf_m_repartition_api(self.lib,hse=calculation.xc=='hse06',kspace=getattr(self.backend,'hse_kspace',False))
                    else:
                        key={'r':'grid_bounds','o':'orbital_bounds','k':'k_bounds'}[kind]
                        bounds=np.asarray([entry[key] for entry in saved['files']],dtype=np.int32)
                        migrate=(_scf_r_repartition_api(self.lib,hse=calculation.xc=='hse06') if kind=='r' else
                                 _scf_o_repartition_api(self.lib,hse=calculation.xc=='hse06') if kind=='o' else
                                 _scf_k_repartition_api(self.lib,hse=calculation.xc=='hse06',pbe0=calculation.xc=='pbe0'))
                    self._check(migrate(state._token,os.fsencode(restart),saved['ranks'],bounds.ctypes.data))
                else:
                    path=restart/f'rank-{self.comm.rank:08d}.bin'
                    self._check(fn(state._token,os.fsencode(path),2))
                candidate=_scf_candidate_function(self.lib)
                if candidate is None:raise InputError('SCF disk publication protocol missing')
                self._check(candidate(state._token,0,3))
                state._metadata_converged=state.info.converged
                state._scf_restart_origin={'saved_runtime_sha256':saved['runtime_sha256'],
                    'runtime_sha256':self.backend.sha256,
                    'compatible_runtime':saved['runtime_sha256']!=self.backend.sha256}
                if saved.get('accepted_compatibility_declaration') is not None:
                    state._scf_restart_origin['compatibility_declaration']=saved['accepted_compatibility_declaration']
            info=state.info
        except BaseException:
            state.close();raise
        state._metadata_converged=info.converged
        state._identity='salmonpy.retained-gs/1/'+hashlib.sha256(json.dumps(
            [descriptor,self.backend.sha256,self.backend.decomposition,vars(info)],sort_keys=True).encode()).hexdigest()
        if not info.converged and ((steps is None and restart is None) or not state.scf_status['paused']):
            from .dft import _review_scf
            _review_scf(state, allow_unconverged)
        return state

    def load(self,directory,input_file='rt.inp',*,material_id='material'):
        """Read an existing GS checkpoint without SCF or a new restart bundle.

        The input must describe that checkpoint. Integrity checks cannot establish
        the physical provenance of unlabelled legacy binary data.
        """
        import re
        from .embedded_tddft import NativeTDDFTMaterialProvider, NativeTDDFTInitialState
        from .bands import _input_groups,_scalar
        from .config import _identifier
        self._live();error=None
        try:
            _identifier(material_id,'material_id')
            root = Path(directory).expanduser().resolve(strict=True)
            relative = Path(input_file)
            if relative.is_absolute() or '..' in relative.parts:
                raise InputError('relative GS input filename required')
            source_input = (root / relative).read_text(encoding='utf-8')
            if '!SALMONPY_END_INPUT' in source_input or any(len(line) > 256 for line in source_input.splitlines()):
                raise InputError('unsupported input marker or line length')
            groups = _input_groups(source_input)
            molecular = _scalar(groups.get('system', ''), 'yn_periodic', 'y').lower() == 'n'
            if molecular:
                from .isolated_tddft import _molecular_input_assets
                for name in ('info.bin', 'occupation.bin', 'wfn.bin'):
                    if not (root / 'data_for_restart' / name).is_file():
                        raise InputError('missing molecular GS record: ' + name)
                initial = NativeTDDFTInitialState(root, str(relative), _molecular_input_assets(root), 1000)
            else:
                provider = NativeTDDFTMaterialProvider(root, input_file)
                initial = provider.prepare(None)
            if (getattr(self.backend,'_ordinary_rt',False)
                    and _scalar(groups.get('functional',''),'xc','pz').lower()=='hse06'):
                raise InputError('HSE06 requires the fast-HSE runtime, not the HSE-disabled ordinary profile')
            electrons=int(_scalar(groups['system'],'nelec'))
            if electrons<2:raise InputError('positive occupied electronic state required')
            molecular = _scalar(groups['system'], 'yn_periodic', 'y').lower() == 'n'
            if molecular:
                if (_scalar(groups['system'], 'spin', 'unpolarized').lower() != 'unpolarized'
                        or _scalar(groups['system'], 'yn_spinorbit', 'n').lower() != 'n'
                        or _scalar(groups.get('functional', ''), 'xc', '').lower()
                        not in ('pz', 'b3lyp', 'b3lyp3', 'b3lyp5')):
                    raise InputError('molecular GS import requires scalar PZ or B3LYP/VWN3/VWN5')
                if _scalar(groups.get('functional', ''), 'xc', '').lower() == 'pz':
                    from .isolated_tddft import _molecular_pz_api
                    _molecular_pz_api(self.lib)
                states = int(_scalar(groups['system'], 'nstate'))
                _molecular_import_api(self.lib, self.backend, states)
            allowed={'calculation','control','units','system','pseudo','functional','rgrid','kgrid',
                     'atomic_coor','atomic_red_coor','scf','analysis','parallel','tgrid','propagation','emfield','poisson'}
            if set(groups)-allowed:raise InputError('unsupported checkpoint input groups: '+str(set(groups)-allowed))
            groups={key:value for key,value in groups.items() if key not in ('tgrid','propagation','emfield','analysis')}
            groups['calculation']="\n theory='dft'\n"
            if getattr(self.backend,'_fast',False) or molecular:
                groups['functional']=groups.get('functional','')+"\n exx_factor_mode='off',exx_pre_scf_threshold=0\n"
            source=str(initial.directory/'data_for_restart').replace("'","''")+'/'
            groups['control']=("\n sysname='gs', yn_restart='y', read_gs_restart_data='wfn', "
                               "write_gs_restart_data='no', yn_self_checkpoint='n', base_directory='./', \n"
                               f"directory_read_data='{source}'\n")
            if molecular:
                groups['control'] += "\n yn_reset_step_restart='y'\n"
            k,o,x,y,z=self.backend.decomposition
            groups['parallel']=f'\n nproc_k={k},nproc_ob={o},nproc_rgrid={x},{y},{z}\n'
            assets=[]
            for body in groups.values():
                clean=re.sub(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|![^\n]*",
                             lambda m:'' if m[0].startswith('!') else m[0],body)
                for match in re.finditer(r"\b(file_pseudo|file_atom_coor|file_atom_red_coor|file_kw|file_kgrid)\s*(?:\([^)]*\))?\s*=\s*(['\"])(.*?)\2",clean,re.I):
                    name=match[3]
                    if name=='none':continue
                    path=Path(name)
                    if path.is_absolute() or '..' in path.parts:raise InputError('bundle-relative input asset required')
                    assets.append((name,(initial.directory/path).read_bytes()))
            if getattr(self.backend,'_fast',False) and 'y' in _scalar(groups.get('system',''),'yn_symmetry','n'):
                assets.append(('sym.dat',(initial.directory/'sym.dat').read_bytes()))
            if not assets:raise InputError('explicit pseudopotential assets required')
            text=''.join(f'&{key}\n{body}\n/\n' for key,body in groups.items())
            if any(len(line)>256 for line in text.splitlines()):raise InputError('import input line exceeds native 256-character limit')
            from ._hybrid_preflight import audit
            audit(text, layout=self.backend.decomposition, operations=dict(assets).get('sym.dat'))
            fn=getattr(self.lib,'sp_gs_import',None)
            if fn is None:raise InputError('existing-GS import requires a matching runtime')
            from .api import _bind_gs_operations
            _bind_gs_operations(self.lib,('sp_gs_import',))
            descriptor=(material_id,text,initial.manifest,tuple((n,hashlib.sha256(d).hexdigest()) for n,d in assets))
        except Exception as exc:error=str(exc)
        _agree(self.comm,error)
        _agree(self.comm,'checkpoint inputs differ' if any(v!=descriptor for v in self.comm.allgather(descriptor)) else None)
        work=None;error=None
        if self.comm.rank==0:
            try:
                work=Path(tempfile.mkdtemp(prefix='gs-import-',dir=self.backend.work_root))
                (work/'gs.inp').write_text(text, encoding='utf-8')
                for name,data in assets:
                    (work/name).parent.mkdir(parents=True,exist_ok=True)
                    (work/name).write_bytes(data)
            except Exception as exc:error=str(exc)
        error=self.comm.bcast(error,root=0);work=self.comm.bcast(work,root=0)
        _agree(self.comm,error)
        try:
            if molecular:
                if _molecular_input_assets(initial.directory) != initial.manifest:
                    raise InputError('molecular GS assets changed while preparing import')
            else:
                provider.prepare(None)
            if (work/'gs.inp').read_text(encoding='utf-8')!=text:raise InputError('import input differs on this rank')
            for name,data in assets:
                if (work/name).read_bytes()!=data:raise InputError('import asset differs on this rank')
        except Exception as exc:error=str(exc)
        _agree(self.comm,error)
        token=c.c_int64()
        self._check(self._gs_call(work,fn,b'gs.inp',c.byref(token)))
        state=NativeGSState(self,token.value,work,material_id,None)
        state._input_text=source_input;state._input_origin='imported'
        state._electrons=electrons;state._assets=tuple(assets)
        state._identity='salmonpy.imported-gs/1/'+hashlib.sha256(json.dumps(
            [descriptor,self.backend.sha256,self.backend.decomposition],sort_keys=True).encode()).hexdigest()
        if molecular:
            # Bind immutable source bytes, not local ownership or reduction-order metadata.
            state._molecular_restart_identity = hashlib.sha256(json.dumps(
                [material_id, source_input, initial.manifest, self.backend.sha256],
                sort_keys=True).encode()).hexdigest()
        self._states[token.value]=state
        return state

    def load_archive(self,archive,directory,*,converter,executable,pseudopotentials,
                     material_id=None,timeout=300.):
        """Collectively convert GS/2 once on root, then import without SCF.

        Explicit directory retains the converted bundle. This initializes arrays,
        not a complete SCF/native-state checkpoint. Conversion failures precede
        native import; the existing native loader recovery limits still apply.
        """
        from ._gs_archive import load_archive
        return load_archive(self,archive,directory,converter=converter,executable=executable,
                            pseudopotentials=pseudopotentials,material_id=material_id,timeout=timeout)

    def resources(self):
        self._live();counts=np.zeros(3,dtype=np.int32)
        self._check(self.lib.sp_gs_resources(counts.ctypes.data))
        return {'states':int(counts[0]),'live_child_communicators':int(counts[1]),'communicator_slots':int(counts[2])}

    def close(self):
        if self.closed:return
        errors=[]
        if self._td_registry is not None:
            for model in sorted(self._td_registry._models,key=lambda value:value.model_token):
                for state in sorted(model._states,key=lambda value:value.handle):
                    try:state.close()
                    except Exception as exc:errors.append(str(exc))
            try:self._td_registry.close()
            except Exception as exc:errors.append(str(exc))
        for token in sorted(self._states):
            try:self._states[token].close()
            except Exception as exc:errors.append(str(exc))
        if errors:raise RuntimeFailure('GS session cleanup failed: '+str(errors))
        self._native.close();self.closed=True
    def __enter__(self):return self
    def __exit__(self,*args):self.close()


_QUANTITIES={'density':(1,'bohr^-3'),'occupations':(2,'1'),'eigenvalues':(3,'hartree'),
             'forces':(4,'hartree/bohr'),'orbitals':(5,'native orbital amplitude'),'scf_history':(6,'mixed; see columns')}


class NativeGSState:
    def __init__(self,session,token,work,material_id,calculation):
        self.session=session;self._token=token;self.directory=work
        self._material_id=material_id;self._calculation=calculation;self._identity=None;self.closed=False
        self._electrons=None;self._assets=()
        self._input_text=None;self._input_origin='unknown';self._metadata_converged=None
        self._archive_origin=None;self._scf_restart_origin=None
        self._archive_export_context=None;self._archive_export_potentials=()
    @property
    def identity(self):return self._identity
    @property
    def material_id(self):return self._material_id
    @property
    def calculation(self):return self._calculation
    @property
    def archive_origin(self):return self._archive_origin

    @property
    def scf_restart_origin(self):
        return None if self._scf_restart_origin is None else dict(self._scf_restart_origin)

    def input_metadata(self):
        """Return detached declared-input metadata, even after native state close.

        Optional f90nml is imported only here; no native/MPI operation is made.
        """
        from .gs_input import describe_gs_input
        if self._input_text is None:raise InputError('no captured GS input text')
        return describe_gs_input(self._input_text,assets=self._assets,material_id=self.material_id,
                                 origin=self._input_origin,converged=self._metadata_converged)

    def _live(self):
        self.session._live()
        _agree(self.session.comm,'GS state is closed' if self.closed else None)
    @property
    def info(self):
        self._live();stats=np.zeros(4,dtype=np.int32);values=np.zeros(3,dtype=np.float64)
        self.session._check(self.session.lib.sp_gs_info(self._token,stats.ctypes.data,values.ctypes.data))
        if any(self.session.comm.allgather(not bool(np.isfinite(values).all()))):
            raise NumericalError('nonfinite retained GS metadata')
        if getattr(getattr(self.session,'backend',None),'_fast',False) and stats[1]<0:
            return NativeGSInfo(None,None,None,int(stats[0]),None,int(stats[2]),int(stats[3]))
        return NativeGSInfo(*map(float,values),int(stats[0]),None if stats[1]<0 else bool(stats[1]),int(stats[2]),int(stats[3]))
    @property
    def energy_hartree(self):return self.info.energy_hartree
    @property
    def converged(self):return self.info.converged
    @property
    def iterations(self):return self.info.iterations
    def _scf_ready(self):
        self._live();error=None
        try:
            if self.calculation is None or self.calculation.xc not in ('pz','libxc_pz','libxc_pbe','hse06','pbe0','b3lyp','b3lyp3','b3lyp5'):
                raise InputError('active SCF requires a computed supported periodic or molecular owner')
            _configure_scf(self.session.lib)
        except Exception as exc:error=str(exc)
        _agree(self.session.comm,error)
    @property
    def scf_status(self):
        self._scf_ready();values=np.zeros(6,dtype=np.int32)
        self.session._check(self.session.lib.sp_gs_scf_info(self._token,values.ctypes.data))
        result=dict(zip(('paused','iterations','max_iterations','initializations','executed_iterations','snapshots'),map(int,values)))
        result['paused']=bool(result['paused'])
        return result
    @property
    def timing_seconds(self):
        """Rank-local completed intervals; fresh diagnostics, not restart data."""
        self._live();error=None
        try:
            probe=getattr(self.session.lib,'sp_gs_timer_protocol',None)
            if probe is None:raise InputError('state-owned GS timers require a matching explicit runtime')
            probe.argtypes=[];probe.restype=c.c_int
            if probe()!=1:raise InputError('unsupported GS timer protocol')
            fn=self.session.lib.sp_gs_timers
            fn.argtypes=[c.c_int64,c.c_void_p];fn.restype=c.c_int
        except Exception as exc:error=str(exc)
        _agree(self.session.comm,error)
        values=np.zeros(4,dtype=np.float64)
        self.session._check(fn(self._token,values.ctypes.data))
        return dict(zip(('total','initialization','scf_iterations','write_results'),map(float,values)))

    @property
    def checkpoint_capability(self):
        """Collective declaration for memory snapshots of this live SCF owner."""
        from .checkpointing import CheckpointCapability
        # Query the actual live profile: a computed/imported or symmetry owner
        # must not advertise capabilities that its numerical entry rejects.
        _ = self.scf_status
        identity=hashlib.sha256(json.dumps(
            [self.identity,self.material_id,self._token],sort_keys=True).encode()).hexdigest()
        return CheckpointCapability('salmonpy.native-scf-memory/1',('save','restore'),
            tuple(self.session.backend.decomposition),identity=identity)

    def checkpoint_target(self,snapshot=None,*,directory=None):
        """Bind common execution; use snapshot for memory or directory for disk.

        No snapshot is taken here. With a snapshot and candidate protocol1,
        protected staging retains independent numerical data. After the common
        ready vote, publish each returned candidate collectively. Old runtimes
        expose direct-only callbacks, never an in-place protected fallback.
        A disk binding performs no file I/O; stage authenticates files later.
        """
        from .checkpointing import CheckpointTarget
        if directory is not None:
            error=None
            if snapshot is not None:error='select a memory snapshot or a disk directory, not both'
            try:directory=Path(directory).expanduser().resolve()
            except Exception as exc:error=str(exc)
            _agree(self.session.comm,error)
            paths=self.session.comm.allgather(str(directory))
            _agree(self.session.comm,'SCF disk target paths differ' if any(p!=paths[0] for p in paths) else None)
            capability=self.scf_disk_capability
            fn=_scf_candidate_function(self.session.lib)
            candidate=_SCFRestoreCandidate(self,None,fn,directory=directory)
            return CheckpointTarget(capability,save=lambda:self.save_scf(directory),
                restore=lambda:self.restore_scf(directory),stage_restore=candidate.stage,
                discard_restore=lambda unused:candidate.discard())
        capability=self.checkpoint_capability
        error=None
        if snapshot is not None and (not isinstance(snapshot,NativeSCFSnapshot)
                or snapshot._owner is not self or snapshot.closed):
            error='SCF checkpoint target requires an open snapshot of the same live owner'
        _agree(self.session.comm,error)
        fn=None;error=None
        try:fn=_scf_candidate_function(self.session.lib)
        except Exception as exc:error=str(exc)
        _agree(self.session.comm,error)
        candidate=None if snapshot is None or fn is None else _SCFRestoreCandidate(self,snapshot,fn)
        return CheckpointTarget(capability,save=self.snapshot,
            restore=None if snapshot is None else lambda:self.restore(snapshot),
            stage_restore=None if candidate is None else candidate.stage,
            discard_restore=None if candidate is None else lambda unused:candidate.discard())

    @property
    def scf_disk_capability(self):
        """Metadata-only same-build/model/topology disk declaration; no file reads."""
        from .checkpointing import CheckpointCapability
        self._scf_ready();error=None
        try:
            _scf_disk_api(self.session.lib)
        except Exception as exc:error=str(exc)
        _agree(self.session.comm,error)
        identity=hashlib.sha256(json.dumps([self.material_id,self._input_text,
            {name:hashlib.sha256(data).hexdigest() for name,data in self._assets},
            self.session.backend.sha256],sort_keys=True).encode()).hexdigest()
        return CheckpointCapability('salmonpy.native-scf-disk/1',('save','restore'),
            tuple(self.session.backend.decomposition),identity=identity)

    def restore_scf(self,directory):
        """Collectively restore this live owner from authenticated disk data.

        A single owner is staged before publication. Use common protected restore
        for multiple owners; direct restore across several callbacks is non-atomic.
        """
        target=self.checkpoint_target(directory=directory)
        candidate=target.stage_restore()
        return candidate.publish()

    @property
    def scf_spin_field(self):
        """Collectively report auxiliary B(au), Zeeman energy and spin moment(mu_B)."""
        self._scf_ready()
        from .api import _bind_gs_operations
        _bind_gs_operations(self.session.lib,('sp_gs_scf_spin_info',))
        values=np.empty(8,dtype=np.float64)
        self.session._check(self.session._gs_call(self.directory,
            self.session.lib.sp_gs_scf_spin_info,self._token,values.ctypes.data))
        return {'field_au':values[:3].tolist(),'zeeman_energy_hartree':float(values[3]),
                'spin_magnetic_moment_muB':values[4:7].tolist(),
                'energy_without_auxiliary_hartree':float(values[7])}

    def set_scf_spin_field(self,field):
        """Set spin-only B in atomic units; preserve orbitals, restart mixing extrapolation.

        Full-k CPU SOC only. Changing B requires fresh SCF convergence, including
        the final zero-field stage. This is not an orbital/FDTD magnetic field.
        """
        self._scf_ready();error=None
        try:
            value=np.asarray(field)
            if value.shape!=(3,) or value.dtype.kind not in 'iuf' or not np.isfinite(value).all():
                raise InputError('spin field requires three finite real components in atomic units')
            value=np.array(value,dtype=np.float64,copy=True)
            if getattr(self,'_restore_candidate',None) is not None:
                raise InputError('SCF restore candidate owns this state')
            from .api import _bind_gs_operations
            _bind_gs_operations(self.session.lib,('sp_gs_scf_spin_field',))
        except Exception as exc:error=str(exc)
        _agree(self.session.comm,error)
        code=self.session._gs_call(self.directory,
            self.session.lib.sp_gs_scf_spin_field,self._token,value.ctypes.data)
        if code==4:raise NumericalError('Auxiliary spin-field energy is nonfinite; state unchanged')
        self.session._check(code)
        self._metadata_converged=self.info.converged
        return self.scf_spin_field

    @property
    def scf_mixing(self):
        """Current effective coefficient and per-state adaptive controller."""
        self._scf_ready()
        from .api import _bind_gs_operations
        _bind_gs_operations(self.session.lib,('sp_gs_scf_mixing_info',))
        values=np.empty(4,dtype=np.float64);counts=np.empty(8,dtype=np.int32)
        self.session._check(self.session._gs_call(self.directory,
            self.session.lib.sp_gs_scf_mixing_info,self._token,values.ctypes.data,counts.ctypes.data))
        result=dict(zip(('rate','min_rate','growth','best_residual'),map(float,values)))
        result.update(zip(('enabled','patience','cooldown','remaining','streak','changes','last_iteration'),map(int,counts[:7])))
        result['enabled']=bool(result['enabled'])
        result['coefficient']=('mixrate','alpha_mb','beta_p')[counts[7]]
        return result

    def set_scf_adaptive_mixing(self,*,enabled=True,min_rate=.01,growth=1.2,patience=3,cooldown=20):
        """Configure downward-only SCF mixing; no numerical iteration or history reset."""
        self._scf_ready();error=None
        try:
            if type(enabled) is not bool:raise InputError('enabled must be bool')
            from .dft import _positive
            min_rate=_positive(min_rate,'min_rate');growth=_positive(growth,'growth')
            if growth<=1:raise InputError('growth must exceed 1')
            patience=_integer(patience,'patience',1,2**31-2)
            cooldown=_integer(cooldown,'cooldown',0,2**31-2)
            if getattr(self,'_restore_candidate',None) is not None:
                raise InputError('SCF restore candidate owns this state')
            from .api import _bind_gs_operations
            _bind_gs_operations(self.session.lib,('sp_gs_scf_adaptive_mixing',))
        except Exception as exc:error=str(exc)
        _agree(self.session.comm,error)
        self.session._check(self.session._gs_call(self.directory,
            self.session.lib.sp_gs_scf_adaptive_mixing,self._token,int(enabled),min_rate,growth,patience,cooldown))
        return self.scf_mixing

    def set_scf_mixing(self,rate):
        """Set the method's effective coefficient, preserving numerical history.

        Broyden uses alpha_mb, Pulay beta_p, other methods mixrate.
        This collective control is included in subsequent SCF checkpoints.
        """
        self._scf_ready();error=None
        try:
            from .dft import SCFSettings
            rate=SCFSettings(mixing_rate=rate).mixing_rate
            if getattr(self,'_restore_candidate',None) is not None:
                raise InputError('SCF restore candidate owns this state')
            from .api import _bind_gs_operations
            _bind_gs_operations(self.session.lib,('sp_gs_scf_set_mixing',))
        except Exception as exc:error=str(exc)
        _agree(self.session.comm,error)
        self.session._check(self.session._gs_call(self.directory,
            self.session.lib.sp_gs_scf_set_mixing,self._token,rate))

    def extend_scf_limit(self,max_iterations):
        """Collectively increase this state's total SCF budget without iterations.

        Wavefunctions, density, mixing history and counters are unchanged.
        The initial input descriptor stays immutable; snapshots/checkpoints carry
        the current owned runtime cap. A converged state remains converged.
        """
        self._scf_ready();error=None
        try:
            limit=_integer(max_iterations,'max_iterations',1,2**31-2)
            if getattr(self,'_restore_candidate',None) is not None:
                raise InputError('SCF restore candidate owns this state')
            from .api import _bind_gs_operations
            _bind_gs_operations(self.session.lib,('sp_gs_scf_extend_limit',))
        except Exception as exc:error=str(exc)
        _agree(self.session.comm,error)
        if limit<self.scf_status['max_iterations']:
            error='SCF extension cannot decrease the total iteration limit'
        _agree(self.session.comm,error)
        self.session._check(self.session._gs_call(self.directory,
            self.session.lib.sp_gs_scf_extend_limit,self._token,limit))
        return self.scf_status

    def continue_scf(self,*,steps,allow_unconverged=False):
        self._live();error=None
        try:
            from .dft import _review_option
            _review_option(allow_unconverged)
            steps=_integer(steps,'steps',1,2**31-2)
        except Exception as exc:error=str(exc)
        _agree(self.session.comm,error)
        _agree(self.session.comm,'SCF step budgets differ' if any(x!=(steps,allow_unconverged) for x in self.session.comm.allgather((steps,allow_unconverged))) else None)
        self._scf_ready()
        self.session._check(self.session._gs_call(self.directory,self.session.lib.sp_gs_continue,self._token,steps))
        self._metadata_converged=self.info.converged
        if not self.scf_status['paused'] and not self._metadata_converged:
            from .dft import _review_scf
            _review_scf(self, allow_unconverged)
        return self.info
    def snapshot(self):
        self._scf_ready();token=c.c_int64()
        self.session._check(self.session.lib.sp_gs_scf_snapshot(self._token,c.byref(token)))
        return NativeSCFSnapshot(self,token.value)
    def restore(self,snapshot):
        self._live();error=None
        if not isinstance(snapshot,NativeSCFSnapshot) or snapshot._owner is not self or snapshot.closed:
            error='SCF snapshot requires the same live GS owner'
        _agree(self.session.comm,error)
        self._scf_ready()
        self.session._check(self.session._gs_call(self.directory,self.session.lib.sp_gs_scf_restore,self._token,snapshot._token))
        self._metadata_converged=self.info.converged

    def write_scf_report(self,directory):
        """Save residual history as CSV and an optional logarithmic plot.

        Plotting failure warns and leaves the numerical report available.
        New output directory only; collective, with root writing the files.
        """
        self._scf_ready();comm=self.session.comm;error=None
        try:directory=Path(directory).expanduser().resolve()
        except Exception as exc:error=str(exc)
        _agree(comm,error)
        history=self.array('scf_history').values
        info=self.info
        _agree(comm,'SCF report paths differ' if any(p!=str(directory) for p in comm.allgather(str(directory))) else None)
        report=None
        if comm.rank==0:
            try:
                directory.mkdir(parents=True,exist_ok=False)
                import csv
                with (directory/'residuals.csv').open('w',newline='', encoding='utf-8') as stream:
                    writer=csv.writer(stream);writer.writerow(['iteration','residual','threshold','PBE_pre_scf'])
                    writer.writerows(history.T)
                report={'info':vars(info),'columns':['iteration','residual','threshold','PBE_pre_scf'],
                        'metric':self._input_text.split("convergence='")[-1].split("'")[0]
                            if "convergence='" in self._input_text else 'native SCF convergence criterion',
                        'plot_status':'not attempted'}
            except Exception as exc:error=str(exc)
        _agree(comm,error)
        if comm.rank==0:
            figure=None
            try:
                from matplotlib.figure import Figure
                from matplotlib.backends.backend_agg import FigureCanvasAgg
                from matplotlib.ticker import MaxNLocator
                figure=Figure(figsize=(7,6));FigureCanvasAgg(figure)
                detail,axis=figure.subplots(2,1,sharex=True)
                detail.semilogy(history[0],history[1],marker='o')
                detail.set(ylabel=report['metric'],title='Residual detail')
                axis.semilogy(history[0],history[1],marker='o',label='Residual')
                if any(value>0 for value in history[2]):axis.semilogy(history[0],history[2],linestyle='--',label='Threshold')
                axis.set(xlabel='SCF iteration',ylabel=report['metric'])
                figure.suptitle('SCF converged' if info.converged else 'SCF not converged — last iterate retained')
                for panel in (detail,axis):
                    panel.grid(True,which='both',alpha=.25)
                    panel.xaxis.set_major_locator(MaxNLocator(integer=True))
                axis.legend();figure.tight_layout()
                figure.savefig(directory/'residuals.png',dpi=150)
                report['plot_status']='saved'
            except Exception as exc:
                report['plot_status']='unavailable';report['plot_error']=str(exc)
                warnings.warn('SCF data saved; residual plot unavailable: '+str(exc),UserWarning,stacklevel=2)
            finally:
                if figure is not None:figure.clear()
            try:(directory/'report.json').write_text(json.dumps(report,indent=2)+'\n', encoding='utf-8')
            except Exception as exc:
                warnings.warn('Residual CSV saved; report metadata unavailable: '+str(exc),UserWarning,stacklevel=2)
        return directory

    def save_scf(self,directory):
        """Collectively save a complete numerical SCF boundary with rebuild provenance.

        The manifest is committed last. Failed output stays incomplete; never
        overwrite an existing checkpoint. No SCF iterations or exchange calls.
        """
        self._scf_ready();comm=self.session.comm;error=None
        try:
            fn=_scf_disk_api(self.session.lib)
            directory=Path(directory).expanduser().resolve()
            contract=_scf_runtime_contract(self.session)
        except Exception as exc:error=str(exc)
        _agree(comm,error)
        _agree(comm,'SCF output paths differ' if any(p!=str(directory) for p in comm.allgather(str(directory))) else None)
        if comm.rank==0:
            try:directory.mkdir(parents=True,exist_ok=False)
            except Exception as exc:error=str(exc)
        _agree(comm,error)
        path=directory/f'rank-{comm.rank:08d}.bin'
        self.session._check(fn(self._token,os.fsencode(path),0))
        shape=np.ones(7,dtype=np.int64);lower=np.ones(7,dtype=np.int64);ndim=c.c_int()
        self.session._check(self.session.lib.sp_gs_array_info(self._token,5,c.byref(ndim),shape.ctypes.data,lower.ctypes.data))
        grid_shape=np.ones(7,dtype=np.int64);grid_lower=np.ones(7,dtype=np.int64)
        self.session._check(self.session.lib.sp_gs_array_info(self._token,1,c.byref(ndim),grid_shape.ctypes.data,grid_lower.ctypes.data))
        entry=None;error=None
        try:
            digest=_hash(path)
            entry={'name':path.name,'bytes':path.stat().st_size,'sha256':digest,
                   'k_bounds':[int(lower[5]),int(lower[5]+shape[5]-1)],
                   'orbital_bounds':[int(lower[4]),int(lower[4]+shape[4]-1)]}
            entry['grid_bounds']=[[int(grid_lower[i]),int(grid_lower[i]+grid_shape[i]-1)] for i in range(3)]
        except Exception as exc:error=str(exc)
        _agree(comm,error);files=comm.allgather(entry)
        info=self.info;progress=self.scf_status
        record={'schema':'salmonpy.native-scf-disk/1','runtime_sha256':self.session.backend.sha256,
                'decomposition':list(self.session.backend.decomposition),'ranks':comm.size,
                'material_id':self.material_id,'input_text':self._input_text,
                'assets':{name:hashlib.sha256(data).hexdigest() for name,data in self._assets},
                'files':files,'info':vars(info),'progress':progress}
        if contract is not None:record['runtime_contract']=contract
        if self.scf_restart_origin is not None:record['restart_origin']=self.scf_restart_origin
        if comm.rank==0:
            try:(directory/'manifest.json').write_text(json.dumps(record,indent=2)+'\n', encoding='utf-8')
            except Exception as exc:error=str(exc)
        _agree(comm,error)
        try:self.write_scf_report(directory/'diagnostics')
        except Exception as exc:
            warnings.warn('SCF checkpoint saved; residual report unavailable: '+str(exc),UserWarning,stacklevel=2)
        return directory

    def run_molecular_mpi(self, control_comm, *, controller_rank, work_directory):
        """Block on the GS solver ranks while an external E controller drives a copy.

        No GS bundle is written. The caller supplies the existing E/H initialization
        file in a dedicated work directory and owns the control communicator.
        """
        from .isolated_tddft import _run_molecular_from_gs
        return _run_molecular_from_gs(
            self, control_comm, controller_rank=controller_rank,
            work_directory=work_directory,
        )

    def tddft_model(self,*,dt,max_steps=1000):
        from ._gs_tddft import open_model
        return open_model(self,dt,max_steps)
    def export_archive(self,directory,*,orbital_block=16):
        """Collectively export supported GS/2 arrays; root returns the archive.

        Workers return None. This is not a complete SCF/native-handle checkpoint.
        """
        if getattr(getattr(self.session,'backend',None),'_fast',False) and self.calculation is None:
            raise InputError('fast imported GS archive export requires explicit model metadata')
        from ._gs_archive import export_retained
        return export_retained(self,directory,orbital_block)

    def array(self,quantity):
        self._live();error=None
        if not isinstance(quantity,str) or quantity not in _QUANTITIES:
            error='unknown GS array quantity; supported quantity string required'
        elif getattr(getattr(self.session,'backend',None),'_fast',False) and self.calculation is None and quantity=='eigenvalues':
            error='eigenvalues were not computed by fast GS import'
        elif quantity=='forces' and self._calculation is None:
            error='forces were not computed by existing-GS import'
        _agree(self.session.comm,error)
        quantities=self.session.comm.allgather(quantity)
        _agree(self.session.comm,'GS array quantities differ across ranks'
               if any(value!=quantity for value in quantities) else None)
        if quantity=='forces' and getattr(self,'_scf_controlled',False) and self.scf_status['paused']:
            raise InputError('forces are not evaluated at a paused SCF boundary')
        code,unit=_QUANTITIES[quantity];ndim=c.c_int()
        symmetry=getattr(self._calculation,'symmetry',None)
        if quantity=='forces' and symmetry is not None and 'y' in symmetry.directions:
            query=getattr(self.session.lib,'sp_gs_cartesian_force_protocol',None)
            if query is not None:query.argtypes=[];query.restype=c.c_int
            if query is None or query()!=1:
                unit='native force components (Cartesian basis unverified)'
                warnings.warn('Runtime lacks the Cartesian symmetric-force basis declaration; values remain '
                    'available with an unverified basis. Explicitly use a corrected runtime for hartree/bohr.',
                    UserWarning,stacklevel=2)
        shape=np.ones(7,dtype=np.int64);lower=np.ones(7,dtype=np.int64)
        self.session._check(self.session.lib.sp_gs_array_info(self._token,code,c.byref(ndim),shape.ctypes.data,lower.ctypes.data))
        dims=tuple(map(int,shape[:ndim.value]));size=math.prod(dims)
        real=np.empty(size,dtype=np.float64);imag=np.empty(size,dtype=np.float64) if code==5 else None
        self.session._check(self.session.lib.sp_gs_read(self._token,code,real.ctypes.data,
                            None if imag is None else imag.ctypes.data,size))
        if imag is None:values=real
        else:
            values=np.empty(size,dtype=np.complex128)
            values.real=real;values.imag=imag
        if any(self.session.comm.allgather(not bool(np.isfinite(values).all()))):
            raise NumericalError('nonfinite retained GS array: '+quantity)
        frozen=np.frombuffer(values.tobytes(),dtype=values.dtype).reshape(dims,order='F')
        return NativeGSArray(frozen,tuple(map(int,lower[:ndim.value])),quantity,unit)
    def close(self):
        if self.session.closed and self.closed:return
        self.session._native._live()
        candidate=getattr(self,'_restore_candidate',None)
        descriptor=(self._token,self.closed,candidate is not None)
        _agree(self.session.comm,'state close selections differ' if any(
            v!=descriptor for v in self.session.comm.allgather(descriptor)) else None)
        if self.closed:return
        if candidate is not None:candidate.close()
        self.session._check(self.session.lib.sp_gs_close(self._token))
        self.closed=True;self.session._states.pop(self._token,None)
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
