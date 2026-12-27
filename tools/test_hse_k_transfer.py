"""Manual Fortran HSE checks: k/history transfer, packed columns or learned alignment."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='new build/result directory')
    parser.add_argument('--compiler', default='gfortran')
    parser.add_argument('--blas', help='host BLAS/LAPACK library path for dense tests')
    parser.add_argument('--packed-build', type=Path, help='audited MPI HSE build record for packed-column tests')
    parser.add_argument('--alignment', action='store_true', help='test learned dense-column alignment with --packed-build')
    parser.add_argument('--mpi-ranks', nargs='+', type=int, default=[2], help='packed-test rank counts; each uses one thread')
    args = parser.parse_args()
    if args.packed_build is None and args.blas is None:
        parser.error('--blas is required for dense tests')
    if args.alignment and (args.packed_build is None or args.blas is None):
        parser.error('--alignment requires --packed-build and --blas')
    if any(n < 1 for n in args.mpi_ranks):
        parser.error('MPI rank counts must be positive')
    repo = Path(__file__).resolve().parents[1]
    out = args.output.resolve()
    out.mkdir(exist_ok=False)
    if args.packed_build is not None:
        _test_packed(args, repo, out)
        return
    source = repo / 'salmonpy/native_adapters/hse_checkpoint.f90'
    text = source.read_text(encoding='utf-8')
    marker = '! BEGIN HSE K TRANSFER'
    if marker not in text:
        raise AssertionError('HSE k transfer implementation missing')
    helpers = text.split(marker, 1)[1].rsplit('end module hse_checkpoint', 1)[0]
    start = text.index(' logical function valid_history(')
    end = text.index(' end function', start) + len(' end function')
    validation = text[start:end]
    start = text.index(' logical function same_metadata(')
    end = text.index(' end function', start) + len(' end function')
    validation += '\n' + text[start:end]
    start = text.index(' type kernel_metadata\n')
    end = text.index(' end type', start) + len(' end type')
    metadata_type = text[start:end]
    (out / 'transfer.inc').write_text(helpers + '\n' + validation + '\n', encoding='utf-8')
    fixture = '''module transfer_fixture
     use exx_ace,only:s_exx_ace,exx_ace_apply
     use exx_factor_history,only:s_factor_history
     use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_value,ieee_quiet_nan,ieee_positive_inf
     implicit none
     contains
     include 'transfer.inc'
    end module
    program test_transfer
     use transfer_fixture
     implicit none
     type(kernel_metadata)::saved_meta,fresh_meta
     type(s_exx_ace)::whole,local,ace_donor,ace_target
     type(s_factor_history),allocatable::history(:),donor_history(:)
     complex(8),allocatable::donor(:,:,:),psi(:,:,:),control(:,:,:),action(:,:,:),saved(:,:,:)
     integer::lo(4),hi(4),case_id,reverse,part,p,k,i,j,first,count,status,a,b
     logical::initial
     lo=[1,1,3,2];hi=[4,2,4,3]
     allocate(whole%factors(3,2,4),psi(3,2,4),control(3,2,4))
     whole%dv=.125d0
     do k=1,4
     do j=1,2
     do i=1,3
     whole%factors(i,j,k)=cmplx(real(i+10*j+100*k,8),real(i-j-k,8),8)
     psi(i,j,k)=cmplx(real(i+j+k,8)*.125d0,real(i-j,8)*.25d0,8)
     enddo
     enddo
     enddo
     call exx_ace_apply(whole,psi,control,status)
     if(status/=0)stop 1
     do case_id=1,4
     first=lo(case_id);count=hi(case_id)-first+1
     do reverse=0,1
     initial=.true.;status=0;local%dv=whole%dv
     do part=1,2
     p=part
     if(reverse==1)p=3-part
     allocate(donor(3,2,2),donor_history(2))
     donor=whole%factors(:,:,2*p-1:2*p)
     do i=1,2
     k=2*p-2+i
     allocate(donor_history(i)%x(3,2,3))
     donor_history(i)%x=cmplx(real(k,8),-real(k,8),8)
     donor_history(i)%g=real(k,8)
     donor_history(i)%b=[real(k,8),-real(k,8)]
     donor_history(i)%coeff=[.125d0*real(k,8),.25d0*real(k,8)]
     donor_history(i)%ready=modulo(k,2)==0
     donor_history(i)%count=k+4;donor_history(i)%last=k+10
     donor_history(i)%teachers=k;donor_history(i)%interval=2;donor_history(i)%n_teach=4
     enddo
     ace_donor%factors=donor;ace_donor%dv=whole%dv;ace_donor%condition=real(p,8)
     call hse_merge_k_ace(local,ace_donor,initial,2*p-1,2,first,count,status)
     call hse_merge_k_history(history,donor_history,initial,2*p-1,2,first,count,status)
     if(status/=0)stop 2
     initial=.false.
     donor=0d0
     do i=1,2
     donor_history(i)%x=0d0;donor_history(i)%g=-9d0
     enddo
     deallocate(donor,donor_history)
     enddo
     if(any(local%factors/=whole%factors(:,:,first:hi(case_id))))stop 3
     do i=1,count
     k=first+i-1
     if(any(history(i)%x/=cmplx(real(k,8),-real(k,8),8)))stop 4
     if(any(history(i)%g/=real(k,8)))stop 5
     if(any(history(i)%b/=[real(k,8),-real(k,8)]))stop 16
     if(any(history(i)%coeff/=[.125d0*real(k,8),.25d0*real(k,8)]))stop 17
     if(history(i)%interval/=2.or.history(i)%n_teach/=4)stop 18
     if(history(i)%ready.neqv.(modulo(k,2)==0))stop 19
     if(history(i)%count/=k+4.or.history(i)%last/=k+10.or.history(i)%teachers/=k)stop 6
     enddo
     allocate(action(3,2,count))
     call exx_ace_apply(local,psi(:,:,first:hi(case_id)),action,status)
     if(status/=0.or.any(action/=control(:,:,first:hi(case_id))))stop 7
     deallocate(action,history,local%factors)
     enddo
     enddo
     ! Whole dense ACE ownership: preserve dv, combine condition diagnostics,
     ! and leave the accepted target unchanged on a later invalid donor.
     ace_donor=whole
     ace_donor%condition=2d0
     status=0
     call hse_merge_k_ace(ace_target,ace_donor,.true.,1,4,2,2,status)
     if(status/=0.or.ace_target%dv/=whole%dv.or.ace_target%condition/=2d0)stop 30
     if(any(ace_target%factors/=whole%factors(:,:,2:3)))stop 31
     ace_donor%condition=3d0
     call hse_merge_k_ace(ace_target,ace_donor,.false.,1,4,2,2,status)
     if(status/=0.or.ace_target%condition/=3d0)stop 32
     ace_donor%dv=2d0*whole%dv
     call hse_merge_k_ace(ace_target,ace_donor,.false.,1,4,2,2,status)
     if(status==0.or.ace_target%dv/=whole%dv.or.ace_target%condition/=3d0)stop 33
     ace_donor%dv=whole%dv;ace_donor%packed=.true.;status=0
     call hse_merge_k_ace(ace_target,ace_donor,.true.,1,4,2,2,status)
     if(status==0.or.any(ace_target%factors/=whole%factors(:,:,2:3)))stop 34
     ace_donor%packed=.false.;ace_donor%metric_distributed=.true.;status=0
     call hse_merge_k_ace(ace_target,ace_donor,.true.,1,4,2,2,status)
     if(status==0.or.ace_target%metric_distributed)stop 35
     ace_donor%metric_distributed=.false.;status=0
     ace_donor%factors(1,1,1)=cmplx(ieee_value(0d0,ieee_positive_inf),0d0,8)
     call hse_merge_k_ace(ace_target,ace_donor,.true.,1,4,2,2,status)
     if(status==0.or.any(ace_target%factors/=whole%factors(:,:,2:3)))stop 36
     ! Non-finite donor values and history metadata leave an accepted candidate intact.
     allocate(donor(3,2,4),local%factors(3,2,4),donor_history(4),history(4))
     local%factors=whole%factors;saved=local%factors
     donor=whole%factors;donor(1,1,1)=cmplx(ieee_value(0d0,ieee_quiet_nan),0d0,8)
     status=0
     call hse_merge_k_array(local%factors,donor,.true.,1,4,1,4,status)
     if(status==0.or.any(local%factors/=saved))stop 8
     donor=whole%factors;donor(1,1,1)=cmplx(0d0,ieee_value(0d0,ieee_positive_inf),8)
     status=0
     call hse_merge_k_array(local%factors,donor,.true.,1,4,1,4,status)
     if(status==0.or.any(local%factors/=saved))stop 9
     donor=whole%factors;status=0
     call hse_merge_k_array(local%factors,donor,.true.,0,4,1,4,status)
     if(status==0.or.any(local%factors/=saved))stop 10
     history(1)%last=99;donor_history(1)%g(1,1)=ieee_value(0d0,ieee_quiet_nan)
     status=0
     call hse_merge_k_history(history,donor_history,.true.,1,4,1,4,status)
     if(status==0.or.history(1)%last/=99)stop 11
     donor_history(1)%g=0d0
     allocate(donor_history(1)%x(3,2,3))
     donor_history(1)%x=0d0
     donor_history(1)%x(1,1,1)=cmplx(ieee_value(0d0,ieee_quiet_nan),0d0,8)
     status=0
     call hse_merge_k_history(history,donor_history,.true.,1,4,1,4,status)
     if(status==0.or.history(1)%last/=99)stop 12
     status=0
     call hse_merge_k_array(local%factors,donor,.true.,huge(0),4,1,4,status)
     if(status==0.or.any(local%factors/=saved))stop 13
     status=0
     call hse_merge_k_array(local%factors,donor,.true.,1,3,1,4,status)
     if(status==0.or.any(local%factors/=saved))stop 14
     status=0
 call hse_k_overlap(1,huge(0),1,4,a,b,status)
 if(status/=0.or.a/=1.or.b/=4)stop 15
 saved_meta%n=[2,1,1];saved_meta%mesh=[4,1,1]
     saved_meta%ng=2;saved_meta%nk=4;saved_meta%nq=4;saved_meta%block=1;saved_meta%phase_start=1
     allocate(saved_meta%phase(2,4))
     do k=1,4
     saved_meta%phase(:,k)=cmplx(real(k,8),-real(k,8),8)
     enddo
     fresh_meta=saved_meta
     deallocate(fresh_meta%phase)
     allocate(fresh_meta%phase(2,2))
     fresh_meta%phase=saved_meta%phase(:,2:3);fresh_meta%phase_start=2
     if(.not.hse_partition_metadata_matches(saved_meta,fresh_meta,[1,4]))stop 20
     if(hse_partition_metadata_matches(saved_meta,fresh_meta,[2,4]))stop 21
     saved_meta%phase(1,2)=9d0
     if(hse_partition_metadata_matches(saved_meta,fresh_meta,[1,4]))stop 22
     saved_meta%phase(1,2)=cmplx(2d0,-2d0,8)
     saved_meta%phase(1,4)=ieee_value(0d0,ieee_quiet_nan)
     if(hse_partition_metadata_matches(saved_meta,fresh_meta,[1,4]))stop 23
     saved_meta%phase(1,4)=cmplx(4d0,-4d0,8)
     saved_meta%mesh(1)=5
     if(hse_partition_metadata_matches(saved_meta,fresh_meta,[1,4]))stop 24
     saved_meta%mesh(1)=4
     if(.not.hse_partition_metadata_matches(saved_meta,fresh_meta,[1,4]))stop 25
     if(fresh_meta%phase_start/=2.or.size(fresh_meta%phase,2)/=2)stop 26
     if(any(fresh_meta%phase(:,1)/=cmplx(2d0,-2d0,8)))stop 27
     ! Orbital columns, including donor order reversal and partial targets.
     allocate(action(3,2,4))
     do case_id=1,3
     first=1;count=2
     if(case_id==2)count=1
     if(case_id==3)then
       first=2;count=1
     endif
     do reverse=0,1
     initial=.true.;status=0
     do part=1,2
       p=part
       if(reverse==1)p=3-part
       ace_donor%factors=whole%factors(:,p:p,:)
       ace_donor%dv=whole%dv;ace_donor%condition=real(p,8)
       call hse_merge_o_ace(local,ace_donor,initial,p,1,first,count,status)
       if(status/=0)stop 50
       initial=.false.
     enddo
     if(any(local%factors/=whole%factors(:,first:first+count-1,:)))stop 51
     if(case_id==1)then
       call exx_ace_apply(local,psi,action,status)
       if(status/=0.or.any(action/=control))stop 52
     endif
     enddo
     enddo
     saved=local%factors
     ace_donor%factors=whole%factors(:,1:1,:)
     ace_donor%factors(1,1,1)=ieee_value(0d0,ieee_quiet_nan)
     status=0
     call hse_merge_o_ace(local,ace_donor,.false.,1,1,2,1,status)
     if(status==0.or.any(local%factors/=saved))stop 53
     ace_donor%factors=whole%factors(:,1:1,:)
     status=0
     call hse_merge_o_ace(local,ace_donor,.true.,1,2,1,2,status)
     if(status==0.or.any(local%factors/=saved))stop 54
     if(allocated(history))deallocate(history)
     if(allocated(donor_history))deallocate(donor_history)
     allocate(donor_history(2))
     do k=1,2
       donor_history(k)%count=3;donor_history(k)%last=10;donor_history(k)%teachers=2
       donor_history(k)%ready=.true.;donor_history(k)%g=2d0;donor_history(k)%coeff=[.2d0,.1d0]
       allocate(donor_history(k)%x(3,1,3))
       donor_history(k)%x=cmplx(real(k,8),-real(k,8),8)
     enddo
     status=0
     call hse_merge_o_history(history,donor_history,.true.,1,1,1,2,status)
     if(status/=0)stop 55
     do k=1,2
       donor_history(k)%x=cmplx(real(k+2,8),-real(k+2,8),8)
     enddo
     call hse_merge_o_history(history,donor_history,.false.,2,1,1,2,status)
     if(status/=0.or.any(history(1)%x(:,1,:)/=cmplx(1d0,-1d0,8)))stop 56
     if(any(history(2)%x(:,2,:)/=cmplx(4d0,-4d0,8)).or..not.all(history%ready))stop 57
     saved=history(1)%x
     donor_history(1)%coeff=[.3d0,.1d0];status=0
     call hse_merge_o_history(history,donor_history,.false.,2,1,1,2,status)
     if(status==0.or.any(history(1)%x/=saved))stop 58
     donor_history(1)%coeff=[.2d0,.1d0]
     donor_history(2)%x(1,1,1)=ieee_value(0d0,ieee_quiet_nan);status=0
     call hse_merge_o_history(history,donor_history,.false.,2,1,1,2,status)
     if(status==0.or.any(history(1)%x/=saved))stop 59
     deallocate(donor_history)
     status=0
     call hse_merge_o_history(history,donor_history,.true.,1,1,1,2,status)
     if(status/=0.or.allocated(history))stop 60
     print *,'HSE k transfer PASS: 8 layouts/orders, real ACE action, independent history, NaN/Inf rejection'
    end program
    '''
    fixture = fixture.replace('     implicit none\n     contains', '     implicit none\n' + metadata_type + '\n     contains', 1)
    (out / 'test.f90').write_text(fixture, encoding='utf-8')
    checker = repo / 'tools/check_forbidden_eigensolvers.py'

    def run(command):
        subprocess.run([str(value) for value in command], cwd=out, check=True)

    run([sys.executable, checker, '--source-root', repo / 'runtime/sources/solver/src'])
    run([sys.executable, checker, '--source-root', source.parent])
    run([sys.executable, checker, '--source-root', out])
    objects = []
    for path in [repo / 'runtime/sources/solver/src/xc/exx_ace.f90',
                 repo / 'runtime/sources/solver/src/xc/exx_factor_history.f90', out / 'test.f90']:
        obj = out / (path.stem + '.o')
        run([args.compiler, '-O0', '-g', '-fcheck=all', '-ftrapv', '-ffpe-trap=invalid,zero,overflow',
             '-ffree-line-length-none', '-J', out, '-I', out, '-c', path, '-o', obj])
        objects.append(obj)
    run([sys.executable, checker, '--object-tree', out])
    run([args.compiler, *objects, Path(args.blas).resolve(), '-o', out / 'test_transfer'])
    run([out / 'test_transfer'])
    (out / 'checks.json').write_text(json.dumps({
        'passed': True,
        'layouts_and_donor_orders': 8,
        'ACE_action_matches': True,
        'orbital_column_layouts_and_orders': 6,
        'orbital_ACE_action_matches': True,
        'history_ownership_independent': True,
        'dense_ACE_metadata_preserved': True,
        'unsupported_ACE_preserves_candidate': True,
        'donor_kernel_phase_checked': True,
        'nonfinite_donors_preserve_candidate': True,
        'no_GS_or_MPI': True,
        'binary_sha256': hashlib.sha256((out / 'test_transfer').read_bytes()).hexdigest(),
    }, indent=2) + '\n', encoding='utf-8')



def _test_packed(args, repo, out):
    """Compile actual value transfer and apply real MPI ACE; no GS or RT."""
    import os
    records = []
    seen = set()
    record_path = args.packed_build.resolve()
    while record_path not in seen:
        seen.add(record_path)
        record = json.loads(record_path.read_text(encoding='utf-8'))
        if record.get('status') != 'built-and-audited':
            raise ValueError('audited build record required')
        library = Path(record['library']).resolve()
        if hashlib.sha256(library.read_bytes()).hexdigest() != record['sha256']:
            raise ValueError('dependency library checksum differs')
        records.append((record, library))
        if 'dependency_build' not in record:
            break
        record_path = Path(record['dependency_build']).resolve()
    else:
        raise ValueError('cyclic build dependencies')
    record, library = records[0]
    command = next(c.copy() for c in record['commands']
                   if '-c' in c and Path(c[c.index('-c') + 1]).name == 'hse_checkpoint.f90')
    checker = repo / 'tools/check_forbidden_eigensolvers.py'
    environment = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                       VECLIB_MAXIMUM_THREADS='1', MKL_NUM_THREADS='1')

    def run(command):
        subprocess.run([str(v) for v in command], cwd=out, env=environment, check=True)

    source_roots = {repo / 'salmonpy/native_adapters', repo / 'runtime/sources/solver/src'}
    for item, unused_library in records:
        for c in item['commands']:
            if c[0] == 'cmake' and '-S' in c:
                source_roots.add(Path(c[c.index('-S') + 1]) / 'src')
    if len(source_roots) == 2:
        raise ValueError('dependency source provenance unavailable for audit')
    for source in sorted(source_roots):
        run([sys.executable, checker, '--source-root', source])
    command = [('-J' + str(out) if x.startswith('-J') else x) for x in command]
    command.insert(1, '-I' + str(out))
    source = repo / 'salmonpy/native_adapters/hse_checkpoint.f90'
    command[command.index('-c') + 1] = str(source)
    command[command.index('-o') + 1] = str(out / 'hse_checkpoint.o')
    run(command)
    if args.alignment:
        for name in ('exx_factor_history', 'exx_orbitals'):
            compile_command = command.copy()
            compile_command[compile_command.index('-c') + 1] = str(repo / 'runtime/sources/solver/src/xc' / (name + '.f90'))
            compile_command[compile_command.index('-o') + 1] = str(out / (name + '.o'))
            run(compile_command)
    fixture = ALIGNMENT_FIXTURE if args.alignment else PACKED_FIXTURE
    (out / 'test.f90').write_text(fixture, encoding='utf-8')
    run([sys.executable, checker, '--source-root', out])
    includes = [x for x in command if x.startswith('-I')]
    run([command[0], '-O0', '-g', '-fcheck=all', '-ffree-line-length-none',
         '-I' + str(out), *includes, '-c', out / 'test.f90', '-o', out / 'test.o'])
    for root in sorted({p.parent for unused_record, p in records} | {out}):
        run([sys.executable, checker, '--object-tree', root])
    from build_embedded_tddft import mpi_link_command
    executable = out / 'test_transfer'
    additional = (['-fopenmp', args.blas] + [str(out / (name + '.o'))
                  for name in ('exx_factor_history', 'exx_orbitals')]) if args.alignment else []
    run(mpi_link_command([command[0], str(out / 'test.o'), *additional, str(out / 'hse_checkpoint.o'),
                          str(library), '-o', str(executable)]))
    fingerprint = hashlib.sha256(executable.read_bytes()).hexdigest()
    for ranks in args.mpi_ranks:
        if hashlib.sha256(executable.read_bytes()).hexdigest() != fingerprint:
            raise ValueError('validated test executable changed')
        run(['mpiexec', '-n', ranks, executable])
    (out / 'checks.json').write_text(json.dumps({
        'passed': True,
        'scope': ('learned dense-column alignment/history; no TDDFT/GS/restart claim' if args.alignment
                  else 'packed ACE column values and actual MPI action; no TDDFT/GS/restart claim'),
        'mpi_ranks': args.mpi_ranks,
        'alignment': args.alignment,
        'donor_orders': None if args.alignment else 3,
        'zero_column_donor': None if args.alignment else True,
        'zero_column_targets_tested': any(n > 4 for n in args.mpi_ranks),
        'invalid_source_preserves_target': True,
        'no_dense_materialization_in_transfer': None if args.alignment else True,
        'binary_sha256': fingerprint,
        'checkpoint_source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'dependency_libraries': [dict(path=str(p), sha256=r['sha256']) for r, p in records],
    }, indent=2) + '\n', encoding='utf-8')



ALIGNMENT_FIXTURE = '''program test_alignment
 use mpi
 use exx_orbitals,only:orbital_factor_align,orbital_ace_apply
 use exx_ace,only:s_exx_ace,exx_ace_apply
 use exx_factor_history,only:factor_align,s_factor_history,history_accept,history_predict
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
 implicit none
 complex(8)::ref(5,3),whole(5,3),control(5,3),rotation(3,3)
 complex(8),allocatable::local(:,:),saved(:,:),prediction(:,:)
 type(s_factor_history)::serial,part
 type(s_exx_ace)::full_ace,local_ace
 complex(8),allocatable::targets(:,:,:),actions(:,:,:),reference_action(:,:,:)
 integer::rank,np,code,first,last,n,i,j,step,status,bad
 call MPI_Init(code)
 call MPI_Comm_rank(MPI_COMM_WORLD,rank,code)
 call MPI_Comm_size(MPI_COMM_WORLD,np,code)
 first=1+rank*3/np;last=(rank+1)*3/np;n=last-first+1
 allocate(local(5,n),saved(5,n),prediction(5,n))
 ref=0
 do j=1,3
 do i=1,5
 ref(i,j)=cmplx(.03d0*(i+j),.02d0*(i-j),8)
 if(i==j)ref(i,j)=ref(i,j)+1d0
 enddo
 enddo
 rotation=0
 rotation(1,1)=cos(.37d0);rotation(2,2)=cos(.37d0)
 rotation(1,2)=sin(.37d0);rotation(2,1)=-sin(.37d0)
 rotation(3,3)=cmplx(cos(.21d0),sin(.21d0),8)
 whole=matmul(ref,rotation);control=whole
 call factor_align(control,ref,noop,status)
 if(status/=0)call fail(1)
 local=whole(:,first:last)
 call orbital_factor_align(local,ref(:,first:last),MPI_COMM_SELF,MPI_COMM_WORLD,status)
 if(status/=0.or.maxval(abs(local-control(:,first:last)))>2d-12)call fail(2)
 allocate(full_ace%factors(5,3,2),local_ace%factors(5,n,2))
 allocate(targets(5,n,2),actions(5,n,2),reference_action(5,3,2))
 full_ace%dv=.125d0;local_ace%dv=full_ace%dv
 full_ace%factors(:,:,1)=ref;full_ace%factors(:,:,2)=1.3d0*ref
 local_ace%factors=full_ace%factors(:,first:last,:)
 call exx_ace_apply(full_ace,full_ace%factors,reference_action,status)
 if(status/=0)call fail(13)
 targets=full_ace%factors(:,first:last,:)
 call orbital_ace_apply(local_ace,targets,actions,MPI_COMM_SELF,MPI_COMM_WORLD,status)
 if(status/=0.or.maxval(abs(actions-reference_action(:,first:last,:)))>2d-12)call fail(14)
 do bad=1,2
 local=whole(:,first:last);saved=local;control=ref
 if(rank==0)then
 if(bad==1)control(1,1)=ieee_value(0d0,ieee_quiet_nan)
 if(bad==2)control(1,1)=ieee_value(0d0,ieee_positive_inf)
 endif
 call orbital_factor_align(local,control(:,first:last),MPI_COMM_SELF,MPI_COMM_WORLD,status)
 if(status==0.or.any(local/=saved))call fail(3)
 enddo
 serial%interval=2;serial%n_teach=2;part=serial
 do step=0,10,2
 whole=ref
 do j=1,3
 do i=1,5
 whole(i,j)=whole(i,j)*(1d0+.003d0*step*(i+j)+.0001d0*step**2*i*j)
 enddo
 enddo
 whole=matmul(whole,rotation);control=whole;local=whole(:,first:last)
 call history_accept(serial,control,.125d0,step,noop,status)
 if(status/=0)call fail(4)
 call history_accept(part,local,.125d0,step,sumcolumns,status,align)
 if(status/=0)call fail(5)
 if(part%count/=serial%count.or.part%teachers/=serial%teachers.or.(part%ready.neqv.serial%ready))call fail(6)
 if(maxval(abs(part%g-serial%g))>1d-10.or.maxval(abs(part%b-serial%b))>1d-10)call fail(7)
 if(maxval(abs(part%coeff-serial%coeff))>1d-7)call fail(8)
 if(maxval(abs(part%x-serial%x(:,first:last,:)))>2d-12)call fail(9)
 enddo
 if(.not.part%ready)call fail(10)
 call history_predict(serial,1,control,status)
 if(status/=0)call fail(11)
 call history_predict(part,1,prediction,status)
 if(status/=0.or.maxval(abs(prediction-control(:,first:last)))>2d-10)call fail(12)
 if(rank==0)write(*,*)'Learned orbital alignment, history, prediction and rejection PASS',np
 call MPI_Finalize(code)
 contains
 subroutine fail(value)
 integer,intent(in)::value
 write(0,*)'Learned alignment failure',value,rank
 call MPI_Abort(MPI_COMM_WORLD,value,code)
 end subroutine
 subroutine noop(a)
 complex(8),intent(inout)::a(:,:)
 end subroutine
 subroutine sumcolumns(a)
 complex(8),intent(inout)::a(:,:)
 complex(8)::total(size(a,1),size(a,2))
 call MPI_Allreduce(a,total,size(a),MPI_DOUBLE_COMPLEX,MPI_SUM,MPI_COMM_WORLD,code)
 a=total
 end subroutine
 subroutine align(x,y,status)
 complex(8),intent(inout)::x(:,:)
 complex(8),intent(in)::y(:,:)
 integer,intent(out)::status
 call orbital_factor_align(x,y,MPI_COMM_SELF,MPI_COMM_WORLD,status)
 end subroutine
end program
'''

PACKED_FIXTURE = '''program packed_transfer
 use mpi
 use exx_ace,only:s_exx_ace,exx_ace_apply
 use exx_orbitals,only:orbital_ace_apply
 use hse_checkpoint,only:hse_merge_packed_columns
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_positive_inf
 implicit none
 type(s_exx_ace)::whole,part,donor,control,before,bad
 complex(8)::w(5,4),psi(5,4,1),expected(5,4,1)
 complex(8),allocatable::action(:,:,:)
 integer::i,j,k,np,rank,code,status,first,count,d,rev,source_first,source_count,nnz,p
 integer,parameter::starts(3)=[1,2,2],counts(3)=[1,0,3],third(3)=[2,1,3]
 call MPI_Init(code)
 call MPI_Comm_rank(MPI_COMM_WORLD,rank,code)
 call MPI_Comm_size(MPI_COMM_WORLD,np,code)
 count=4/np
 if(rank<mod(4,np))count=count+1
 first=rank*(4/np)+min(rank,mod(4,np))+1
 w=(0d0,0d0)
 w(1,1)=(1d0,1d0);w(3,1)=2d0
 w(2,3)=(3d0,-1d0);w(4,3)=4d0
 w(1,4)=5d0;w(4,4)=(1d0,1d0);w(5,4)=2d0
 whole%packed=.true.;whole%grid_rows=5;whole%dv=.125d0;whole%condition=2d0
 allocate(whole%offset(5),whole%row(7),whole%values(7),whole%metric_factor(4,4))
 whole%metric_factor=(0d0,0d0)
 do j=1,4
 whole%metric_factor(j,j)=.25d0*real(j,8)
 do i=1,5
 psi(i,j,1)=cmplx(real(i+j,8)*.125d0,real(i-j,8)*.25d0,8)
 enddo
 enddo
 whole%metric_factor(1,3)=(.125d0,.0625d0)
 p=1
 do j=1,4
 whole%offset(j)=p
 do i=1,5
 if(w(i,j)==(0d0,0d0))cycle
 whole%row(p)=i;whole%values(p)=w(i,j);p=p+1
 enddo
 enddo
 whole%offset(5)=p
 allocate(control%factors(5,4,1));control%dv=whole%dv
 control%factors(:,:,1)=matmul(w,whole%metric_factor)
 call exx_ace_apply(control,psi,expected,status)
 if(status/=0)call fail(1)
 allocate(action(5,count,1))
 do rev=0,2
 do k=1,3
 d=k
 if(rev==1)d=4-k
 if(rev==2)d=third(k)
 source_first=starts(d);source_count=counts(d)
 call slice(source_first,source_count,donor)
 status=0
 call hse_merge_packed_columns(part,donor,k==1,source_first,source_count,first,count,status)
 if(status/=0)call fail(2)
 donor%values=-99d0;donor%metric_factor=-99d0
 enddo
 call orbital_ace_apply(part,psi(:,first:first+count-1,:),action,MPI_COMM_SELF,MPI_COMM_WORLD,status)
 if(status/=0)call fail(3)
 if(any(abs(action-expected(:,first:first+count-1,:))>2d-12))call fail(4)
 if(size(part%offset)/=count+1.or.part%offset(1)/=1)call fail(5)
 if(any(part%metric_factor/=whole%metric_factor))call fail(6)
 before=part
 call slice(1,4,donor)
 bad=donor;bad%offset(1)=0;status=0
 call reject(bad,.true.,1,4,7)
 bad=donor;bad%row(1)=6;status=0
 call reject(bad,.true.,1,4,8)
 bad=donor;bad%values(1)=cmplx(ieee_value(0d0,ieee_positive_inf),0d0,8);status=0
 call reject(bad,.true.,1,4,9)
 bad=donor;bad%metric_factor(1,1)=2d0;status=0
 call reject(bad,.false.,1,4,10)
 bad=donor;bad%metric_distributed=.true.;status=0
 call reject(bad,.true.,1,4,11)
 bad=donor;status=0
 call reject(bad,.true.,2,4,12)
 enddo
 if(rank==0)write(*,*)'Packed ACE transfer and real MPI action PASS',np
 call MPI_Finalize(code)
contains
 subroutine fail(n)
 integer,intent(in)::n
 write(0,*)'Packed ACE failure',n,rank
 call MPI_Abort(MPI_COMM_WORLD,n,code)
 end subroutine
 subroutine reject(value,initial,lo,n,error)
 type(s_exx_ace),intent(in)::value
 logical,intent(in)::initial
 integer,intent(in)::lo,n,error
 call hse_merge_packed_columns(part,value,initial,lo,n,first,count,status)
 if(status==0)call fail(error)
 if(any(part%offset/=before%offset).or.any(part%row/=before%row))call fail(20+error)
 if(any(part%values/=before%values).or.any(part%metric_factor/=before%metric_factor))call fail(40+error)
 end subroutine
 subroutine slice(lo,n,value)
 integer,intent(in)::lo,n
 type(s_exx_ace),intent(out)::value
 integer::a,b
 a=whole%offset(lo);b=whole%offset(lo+n)-1
 value=whole
 deallocate(value%offset,value%row,value%values)
 value%offset=whole%offset(lo:lo+n)-a+1
 value%row=whole%row(a:b);value%values=whole%values(a:b)
 end subroutine
end program
'''


if __name__ == "__main__":
    main()
