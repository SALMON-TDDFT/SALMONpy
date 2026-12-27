"""Make a test-only observer for a freshly audited build_fast_hse_mpi build."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

from build_embedded_tddft import mpi_link_command

root = Path(__file__).resolve().parents[1]
vv10 = sys.argv[4:] == ['--vv10']
halo = sys.argv[4:] == ['--halo']
molecular_cam = sys.argv[4:] == ['--molecular-cam']
periodic = sys.argv[4:] == ['--periodic-cam']
build, out, checker = map(lambda x: Path(x).resolve(), sys.argv[1:4] if vv10 or halo or periodic or molecular_cam else sys.argv[1:])
record = json.loads((build/'build.json').read_text(encoding='utf-8'))
src = root/'runtime/sources/solver/src'
rel = 'gs/init_gs.f90' if halo else 'gs/scf_iteration_dft.f90'
if vv10:
    rel = 'xc/salmon_xc.f90'
if periodic:
    rel = 'xc/exx_native.f90'
digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
if digest(record['library']) != record['sha256'] or digest(src/rel) != record['source_hashes']['src/'+rel]:
    raise ValueError('production library or SCF source mismatch')
out.mkdir()
text = (src/rel).read_text(encoding='utf-8')
def insert(anchor, code):
    global text
    if text.count(anchor) != 1:
        raise ValueError(anchor)
    text = text.replace(anchor, code+'\n'+anchor)

if vv10:
    insert('        system%xc_work%eexc_tmp=system%xc_work%eexc_tmp+reshape(energy,mg%num)', """
        block
          integer::unit,spin_index
          open(newunit=unit,file='vv10.bin',access='stream',form='unformatted',status='replace')
          write(unit) mg%num,system%hgs,system%hvol,bc,density,system%xc_work%eexc_tmp
          do spin_index=1,2
            write(unit) Vxc(spin_index)%f(lo(1):hi(1),lo(2):hi(2),lo(3):hi(3))
          enddo
          close(unit)
        end block
""")
    insert('      end block\n    endif\n#endif\n    tot_exc=0.d0', """
        block
          integer::unit,spin_index
          open(newunit=unit,file='vv10.bin',access='stream',form='unformatted',position='append')
          write(unit) system%xc_work%eexc_tmp
          do spin_index=1,2
            write(unit) Vxc(spin_index)%f(lo(1):hi(1),lo(2):hi(2),lo(3):hi(3))
          enddo
          close(unit)
        end block
""")
elif periodic:
    insert("  contains\n    subroutine synchronize_fft_layout(times,contiguous,status,automatic)", """
    block
      integer :: u
      character(64)::filename
      write(filename,'(a,i0)')'cam.trace.',info%id_k
      open(newunit=u,file=trim(filename),access='stream',form='unformatted',status='replace')
      write(u) info%ik_s,info%numk,system%vec_k,local,w,exx_state_owner%ace%factors,exx_state_owner%exx_exchange_energy
      close(u)
    end block
""")
elif halo:
    # Recreate the unmasked control in this test-only variant, then apply
    # the requested face/edge mask before orthogonalization.
    mask = '      if(outside_isolated_box())spsi%zwf(ix,iy,iz,is,io,ik,ip) = 0d0'
    if text.count(mask) != 1:
        raise ValueError('unexpected random spinor initializer')
    text = text.replace(mask, '')
    insert('  return\n\nCONTAINS\n\n  ! cf. RSDFT', """
  block
    integer :: unit
    open(newunit=unit,file='initial.bin',access='stream',form='unformatted',status='new')
    write(unit) mg%is,mg%ie,lbound(spsi%zwf),ubound(spsi%zwf),spsi%zwf
    close(unit)
  end block
""")
    insert('  call gram_schmidt(system, mg, info, spsi)', """
  block
    integer :: unit,mode,nout
    if(yn_periodic/='n'.or.any(lg%num/=mg%num).or..not.allocated(spsi%zwf))error stop 'isolated full grid only'
    open(newunit=unit,file='halo.mode',status='old',action='read')
    read(unit,*)mode
    close(unit)
    if(mode<0.or.mode>3)error stop 'invalid synthetic halo mode'
    do iz=lbound(spsi%zwf,3),ubound(spsi%zwf,3)
    do iy=lbound(spsi%zwf,2),ubound(spsi%zwf,2)
    do ix=lbound(spsi%zwf,1),ubound(spsi%zwf,1)
      nout=count([ix,iy,iz]<mg%is.or.[ix,iy,iz]>mg%ie)
      if(nout==0)cycle
      if(mode==3.or.(mode==1.and.nout==1).or.(mode==2.and.nout>1))spsi%zwf(ix,iy,iz,:,:,:,:)=0d0
    enddo
    enddo
    enddo
  end block
""")
else:
    insert('! A fresh SCF invocation', 'integer :: trace_unit\nlogical :: inject')
    insert('   call solve_orbitals(mg,system,info,stencil,spsi,shpsi,sttpsi,srg,cg,ppg,v_local,miter,', """
       if(iter==1)then
         open(newunit=trace_unit,file='spin.trace',access='stream',form='unformatted',status='new')
         write(trace_unit) system%hvol,fg%coef
       endif
       write(trace_unit) iter,merge(1,0,exx_pre_scf(system)),mixing%mixrate
       write(trace_unit) spsi%zwf(mg%is(1):mg%ie(1),mg%is(2):mg%ie(2),mg%is(3):mg%ie(3),:,:,1,1)
       inquire(file='inject.invalid',exist=inject)
       if(inject.and..not.exx_pre_scf(system))system%rocc(1,1,1)=-1d0
    """)
    insert('       call spin_density_residual(spin_density_after', """
           block
             use exx_rt_state,only:s_exx_rt_state
             write(trace_unit) spsi%zwf(mg%is(1):mg%ie(1),mg%is(2):mg%ie(2),mg%is(3):mg%ie(3),:,:,1,1)
             write(trace_unit) spin_density_before,spin_density_after
             select type(owner=>system%salmonpy_hse_owner)
             type is(s_exx_rt_state)
               if(.not.exx_pre_scf(system))then
                 write(trace_unit) owner%cached_source,owner%ace%factors,owner%exx_exchange_energy
               endif
             class default
               error stop 'Missing molecular exchange owner'
             end select
             flush(trace_unit)
           end block
    """)
    assert text.count('end do DFT_Iteration') == 1
    text = text.replace('end do DFT_Iteration','end do DFT_Iteration\nclose(trace_unit)')
(out/'probe.f90').write_text(text,encoding='utf-8')
if molecular_cam:
    fft_rel = 'xc/exx_isolated_fft.f90'
    if digest(src/fft_rel) != record['source_hashes']['src/'+fft_rel]:
        raise ValueError('isolated FFT source mismatch')
    text = (src/fft_rel).read_text(encoding='utf-8')
    insert('  call isolated_exchange_compress(source,occupation,dv,local_action,candidate,candidate_energy,local_error)', """
  block
    integer :: u
    if(ranks/=1)error stop 'single rank molecular probe only'
    open(newunit=u,file='action.trace',access='stream',form='unformatted',status='replace')
    write(u) local_action
    close(u)
  end block
""")
    (out/'action.f90').write_text(text,encoding='utf-8')
def audit(option, path):
    subprocess.run([sys.executable,checker,option,path],check=True)
audit('--source-root',src)
audit('--source-root',out)
b = build/'build'
cwd = b/'src'
cmd = shlex.split((cwd/'CMakeFiles/salmon.dir/link.txt').read_text(encoding='utf-8'))
includes = []
if vv10:
    flags = (cwd/'CMakeFiles/salmon.dir/flags.make').read_text(encoding='utf-8')
    includes = shlex.split(next(line.split('=', 1)[1] for line in flags.splitlines()
                               if line.startswith('Fortran_INCLUDES =')))
subprocess.run([cmd[0],'-cpp','-fopenmp','-fPIC',*includes,'-I'+str(b),'-J'+str(out),'-c','probe.f90','-o','probe.o'],cwd=out,check=True)
if molecular_cam:
    subprocess.run([cmd[0],'-cpp','-fopenmp','-fPIC','-I'+str(b),'-I'+str(src/'xc'),'-J'+str(out),
                    '-c','action.f90','-o','action.o'],cwd=out,check=True)
    cmd[cmd.index('CMakeFiles/salmon.dir/'+fft_rel+'.o')] = str(out/'action.o')
    record['action_probe_sha256'] = digest(out/'action.f90')
audit('--object-tree',build)
audit('--object-tree',out)
lib = out/('probe.dylib' if sys.platform=='darwin' else 'probe.so')
cmd[cmd.index('-o')+1] = str(lib)
cmd.remove('CMakeFiles/salmon.dir/main.f90.o')
cmd[cmd.index('CMakeFiles/salmon.dir/'+rel+'.o')] = str(out/'probe.o')
cmd[1:1] = [str(build/(name+'.o')) for name in ('hse_model_inputs','hse_checkpoint','tddft_context','fast_hse_mpi')]
for item in cmd:
    if item.endswith('.o') and not (cwd/item).resolve().is_relative_to(build) and item not in (str(out/'probe.o'),str(out/'action.o')):
        raise ValueError(item)
subprocess.run(mpi_link_command(cmd,shared=True),cwd=cwd,check=True)
record.update(library=str(lib),sha256=digest(lib),scope='synthetic SOC exchange test only',
              probe_sha256=digest(out/'probe.f90'),status='test-only')
(out/'build.json').write_text(json.dumps(record),encoding='utf-8')
