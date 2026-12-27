"""Exercise production real8 face exchange with a periodic mock, without MPI."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile

MOCK = """
module network_address
 integer :: get_neighbour_rank
end module
module communication
 use iso_c_binding
 implicit none
 integer,parameter :: comm_proc_null=-1
 integer :: active=0, peak=0, waves=0, words=0, ids=0, freed=0
 type request
   type(c_ptr) :: address
   integer :: tag, n
   logical :: live=.false.
 end type
 type(request) :: req(24)
 integer :: queue(2,72)=0, paired(24)=0, me=0, peers(24), ranks=2
contains
 subroutine comm_get_groupinfo(comm,rank,n)
   integer comm,rank,n
   rank=me
   n=ranks
 end subroutine
 integer function comm_send_init(buffer,peer,tag,comm)
   real(8),target,contiguous :: buffer(:,:,:,:)
   integer peer,tag,comm
   if(peer==me.or.peer<0.or.peer>=ranks.or.comm/=5)error stop 1
   ids=ids+1
   peers(ids)=peer
   req(ids)=request(c_loc(buffer),tag,size(buffer),.false.)
   comm_send_init=ids
 end function
 integer function comm_recv_init(buffer,peer,tag,comm)
   real(8),target,contiguous :: buffer(:,:,:,:)
   integer peer,tag,comm
   comm_recv_init=comm_send_init(buffer,peer,tag,comm)
 end function
 subroutine comm_start_all(pair)
   integer pair(:),t,m,id,kind
   if(any(req(pair)%live))error stop 2
   if(active==0)waves=waves+1
   active=active+1
   peak=max(peak,active)
   req(pair)%live=.true.
   ! The persistent cache initializes send then receive for each face.
   do m=1,size(pair)
     id=pair(m)
     kind=2-mod(id,2)
     if(kind==1)words=words+req(id)%n
     t=req(id)%tag
     if(ranks==3)t=t+8*merge(3*me+peers(id),3*peers(id)+me,kind==1)
     if(queue(kind,t)/=0)error stop 40
     queue(kind,t)=id
     call match(t)
   enddo
 end subroutine
 subroutine match(t)
   integer t,s,r
   s=queue(1,t)
   r=queue(2,t)
   if(s==0.or.r==0)return
   if(req(s)%n/=req(r)%n)error stop 3
   paired(r)=s
   queue(:,t)=0
 end subroutine
 subroutine comm_wait_all(pair)
   integer pair(:),s,r
   real(8),pointer :: a(:),b(:)
   if(any(queue/=0).or..not.all(req(pair)%live))error stop 4
   ! Defer data movement until completion to catch premature buffer reuse.
   r=pair(size(pair))
   if(mod(r,2)==0)then
     s=paired(r)
     if(s==0)error stop 26
     call c_f_pointer(req(s)%address,a,[req(s)%n])
     call c_f_pointer(req(r)%address,b,[req(r)%n])
     b=a
     paired(r)=0
   endif
   req(pair)%live=.false.
   active=active-1
 end subroutine
 subroutine comm_free_reqs(pair)
   integer pair(:)
   if(any(req(pair)%live))error stop 5
   freed=freed+size(pair)
 end subroutine
end module
module structures
 type s_rgrid
   integer :: is(3)=1, ie(3)=[2,3,4], nd=1, is_array(3)=0, ie_array(3)=[3,4,5]
 end type
"""

DRIVER = """
program face_test
 use electric_mock, only: electric,save_fields,iter,lr,restart,selected_h
 use communication
 use sendrecv_grid
 implicit none
 type(s_rgrid) :: grid
 type(s_sendrecv_grid) :: one,two
 type(s_sendrecv_grid),allocatable :: absent_cache
 real(8) :: a(0:3,0:4,0:5),b(0:3,0:4,0:5),x(0:3,0:4,0:5),y(0:3,0:4,0:5)
 integer :: neighbours(2,3),i,k,baseline
 integer :: busy(6),limit,ordinal,j,repeat
 integer :: mask,incident,overlaps,expected,h_faces(3)=0
 logical :: ld,tensor
 real(8) :: external(1)
 real(8),dimension(0:3,0:4,0:5,6) :: samples,h,reference
 neighbours=1
 call init_sendrecv_grid(one,grid,1,5,neighbours)
 call init_sendrecv_grid(two,grid,1,5,neighbours)
 do k=1,3
   a=reshape([(real(i+k,8),i=1,size(a))],shape(a))
   a(1,1,1)=-0d0
   b=-a
   x=a
   y=b
   waves=0
   words=0
   peak=0
   call update_face_pair(one,grid,x,y)
   if(waves/=2.or.peak/=6.or.active/=0.or.words/=104)error stop 6
   baseline=words
   waves=0
   words=0
   peak=0
   call update_face_pair(one,grid,a,b,two)
   if(waves/=1.or.peak/=12.or.active/=0.or.words/=baseline)error stop 7
   if(any(transfer(a,[0_8])/=transfer(x,[0_8])))error stop 8
   if(any(transfer(b,[0_8])/=transfer(y,[0_8])))error stop 9
   if(a(0,1,1)/=a(2,1,1).or.b(1,4,1)/=b(1,1,1))error stop 10
 enddo
 call dealloc_cache(one)
 call dealloc_cache(two)
 if(freed/=24.or.ids/=24)error stop 11
 print *, 'PASS: 2 -> 1 waves, 104 doubles per pair, 24 requests freed'

 ! Mix a remote axis, self-periodic axis and a physical boundary.
 ids=0
 freed=0
 neighbours(:,2)=0
 neighbours(:,3)=comm_proc_null
 call init_sendrecv_grid(one,grid,1,5,neighbours)
 call init_sendrecv_grid(two,grid,1,5,neighbours)
 a=reshape([(real(i,8),i=1,size(a))],shape(a))
 b=-a
 x=a
 y=b
 words=0
 waves=0
 call update_face_pair(one,grid,x,y,absent_cache)
 if(words/=48.or.waves/=2.or.active/=0)error stop 12
 words=0
 waves=0
 call update_face_pair(one,grid,a,b,two)
 if(words/=48.or.waves/=1.or.active/=0)error stop 13
 if(any(transfer(a,[0_8])/=transfer(x,[0_8])))error stop 14
 if(any(transfer(b,[0_8])/=transfer(y,[0_8])))error stop 15
 if(a(1,0,1)/=a(1,3,1).or.b(1,1,0)/=-6d0)error stop 16
 call dealloc_cache(one)
 call dealloc_cache(two)
 if(freed/=8.or.ids/=8)error stop 17
 print *, 'PASS: mixed remote, periodic and null faces'
 ! Compare the previous pairwise schedule with the production H schedule.
 do k=1,2
   neighbours=1
   if(k==2)neighbours(:,2:3)=spread([0,comm_proc_null],1,2)
   ids=0
   freed=0
   call init_sendrecv_grid(one,grid,1,5,neighbours)
   call init_sendrecv_grid(two,grid,1,5,neighbours)
   do repeat=1,3
     do j=1,6
       samples(:,:,:,j)=reshape([(real(i+1000*j+repeat,8),i=1,size(a))],shape(a))
       samples(1,1,1,j)=-0d0
     enddo
     reference=samples
     words=0
     waves=0
     peak=0
     do j=1,6,2
       call update_face_pair(one,grid,reference(:,:,:,j),reference(:,:,:,j+1),two)
     enddo
     if(active/=0.or.waves/=3)error stop 18
     baseline=words
     limit=peak
     call replay(two)
     if(any(busy/=[0,limit/2,limit,limit,limit,limit]))error stop 19
     if(peak/=limit.or.waves/=1)error stop 20
     h_faces=[-1,-2,-3]
     call replay(two)
     h_faces=0
     call replay()
     if(any(busy/=0).or.waves/=6)error stop 21
   enddo
   do mask=0,15
     incident=ibits(mask,0,1)
     ld=btest(mask,1)
     external=ibits(mask,2,1)
     tensor=btest(mask,3)
     expected=5
     if(tensor.or.(incident>0.and..not.ld.and.external(1)==0d0))expected=0
     call electric(one,grid,reference,incident,ld,tensor,overlaps,external)
     if(overlaps/=0.or.words/=baseline)error stop 35
     call electric(one,grid,h,incident,ld,tensor,overlaps,external,two)
     if(overlaps/=expected.or.words/=baseline.or.peak/=limit)error stop 36
     if(any(transfer(h,[0_8])/=transfer(reference,[0_8])))error stop 37
     call electric(one,grid,h,incident,ld,tensor,overlaps,external,two,2)
     if(words/=merge(baseline,baseline/2,tensor))error stop 43
     call verify_faces(.true.)
     if(external(1)==0d0)then
       call electric(one,grid,h,incident,ld,tensor,overlaps,second_halo=two)
       if(overlaps/=expected.or.words/=baseline)error stop 38
       if(any(transfer(h,[0_8])/=transfer(reference,[0_8])))error stop 39
     endif
   enddo
   ! Compare the selected modes at every externally visible boundary.
   do mask=0,8
     save_fields=mask>=3.and.mask<=5
     iter=merge(mask,1,save_fields)
     lr=mask==6
     restart=mask==7
     if(mask==8)then
       call electric(one,grid,h,0,.false.,.false.,overlaps,external,two,2,.true.)
     else
       call electric(one,grid,h,0,.false.,.false.,overlaps,external,two,min(mask,2))
     endif
     select case(mask)
     case(1,3)
       if(words/=baseline/2.or.any(selected_h/=0))error stop 44
     case(2,5)
       if(words/=baseline/2.or.any(selected_h/=[-1,-2,-3]))error stop 45
     case default
       if(words/=baseline.or.any(selected_h/=0))error stop 46
     end select
   enddo
   save_fields=.false.
   lr=.false.
   restart=.false.
   print *, 'PASS: 24 E combinations, 9 visibility guards, E+H words',baseline*2,'->',baseline/2+baseline/3
   call dealloc_cache(one)
   call dealloc_cache(two)
   if(freed/=ids)error stop 22
 enddo
 print *, 'PASS: 5 of 6 mock H updates overlap, unchanged payloads and peak requests'
 call ring_test()
contains
 subroutine ring_test()
   type tile
     type(s_rgrid) :: g
     type(s_sendrecv_grid) :: cache
     real(8),allocatable :: v(:,:,:)
   end type
   type(tile) :: tiles(0:2)
   integer :: left,right,axis,width,link(2,3)
   real(8) :: lo,hi
   ranks=3
   ids=0
   freed=0
   do me=0,2
     tiles(me)%g%ie(1)=me+1
     tiles(me)%g%ie_array(1)=me+2
     allocate(tiles(me)%v(0:me+2,0:4,0:5))
     link=comm_proc_null
     link(:,1)=[mod(me+1,3),mod(me+2,3)]
     call init_sendrecv_grid(tiles(me)%cache,tiles(me)%g,1,5,link)
   enddo
   do axis=-3,3
     words=0
     do me=0,2
       associate(t=>tiles(me))
         t%v=-1d0
         do width=1,me+1
           t%v(width,1:3,1:4)=100*me+width
         enddo
         call update_overlap_real8(t%cache,t%g,t%v,srg_begin_real8,axis)
       end associate
     enddo
     do me=2,0,-1
       left=mod(me+2,3)
       right=mod(me+1,3)
       lo=-1d0
       hi=-1d0
       if(axis==0.or.axis==1.or.axis< -1)lo=100*left+left+1
       if(axis==0.or.axis>1)hi=100*right+1
       associate(t=>tiles(me))
         call update_overlap_real8(t%cache,t%g,t%v,srg_end_real8,axis)
         if(any(t%v(0,1:3,1:4)/=lo).or.any(t%v(me+2,1:3,1:4)/=hi))error stop 47
       end associate
     enddo
     if(active/=0.or.words/=merge(72,merge(0,36,axis==-1),axis==0))error stop 48
   enddo
   do me=0,2
     call dealloc_cache(tiles(me)%cache)
   enddo
   if(freed/=12.or.ids/=12)error stop 49
   print *, 'PASS: three unequal tiles, opposite peers and full refresh'
 end subroutine
 subroutine replay(second_halo)
   type(s_sendrecv_grid),optional,intent(inout) :: second_halo
   words=0
   waves=0
   peak=0
   ordinal=0
   h=-1d0
   !INSERT_H_SCHEDULE
   if(active/=0.or.ordinal/=6)error stop 23
   if(h_faces(1)==0)then
     if(words/=baseline.or.any(transfer(h,[0_8])/=transfer(reference,[0_8])))error stop 24
   else
     if(words*3/=baseline)error stop 41
     call verify_faces(.false.)
   endif
 end subroutine
 subroutine verify_faces(electric_field)
   logical electric_field
   integer p,d,axis,side,idx(3),u,v
   do p=1,6
     axis=(p+1)/2
     do d=1,3
       if(.not.electric_field.and.axis==d)cycle
       side=0
       if(electric_field.and.axis/=d)side=grid%ie(d)+1
       do u=1,grid%ie(mod(d,3)+1)
         do v=1,grid%ie(mod(d+1,3)+1)
           idx(d)=side
           idx(mod(d,3)+1)=u
           idx(mod(d+1,3)+1)=v
           if(transfer(h(idx(1),idx(2),idx(3),p),0_8)/= &
              transfer(reference(idx(1),idx(2),idx(3),p),0_8))error stop 42
         enddo
       enddo
     enddo
   enddo
 end subroutine
 subroutine stamp(component)
   integer component
   ordinal=ordinal+1
   if(component/=ordinal)error stop 25
   busy(component)=active
   h(:,:,:,component)=samples(:,:,:,component)
 end subroutine
end program
"""


def magnetic_schedule(src):
    """Keep the real starts and drains, replacing only the numerical updates."""
    text = (src / 'maxwell/fdtd_eh.f90').read_text(encoding='utf-8')
    block = text.split('      !update h\n', 1)[1].split('      if(present(step_guard))', 1)[0]
    names = ['hx_y', 'hx_z', 'hy_z', 'hy_x', 'hz_x', 'hz_y']
    def stamp(match):
        return f'call stamp({names.index(match[1])+1})'
    block, count = re.subn(r'call eh_fd\([^\n]+&\n[^\n]*?,fe%(h[xyz]_[xyz]),[^\n]+', stamp, block)
    if count != 6:
        raise ValueError('unexpected magnetic update sequence')
    serial = '\n'.join(f'        call update_face_pair(one,grid,h(:,:,:,{j}),h(:,:,:,{j+1}))'
                       for j in (1, 3, 5))
    block = block.replace("call eh_sendrecv(fs,fe,'h')", serial)
    for j, name in enumerate(names, 1):
        block = block.replace('fe%'+name, f'h(:,:,:,{j})')
    return block.replace('fs%srg_ng', 'one').replace('fs%mg', 'grid')


def electric_schedule(src):
    """Replay the production branch conditions and post/drain sites with row markers."""
    text = (src / 'maxwell/fdtd_eh.f90').read_text(encoding='utf-8')
    def section(start, end):
        pos = text.index(start)
        return text[pos:text.index(end, pos)]
    names = ['ex_y', 'ex_z', 'ey_z', 'ey_x', 'ez_x', 'ez_y']
    flow = section('      e_faces=0', '      if(fe%inc_num>0) then !add incident current source')
    flow = re.sub(r'call eh_fd\([^\n]+&\n[^\n]*?,fe%(e[xyz]_[xyz]),[^\n]+',
                  lambda m: f'call mark({names.index(m[1])+1},1)', flow)
    flow += '      if(incident>0)call overwrite(2)\n'
    flow += section('      if(ld%enabled) call eh_add_curr', '      if(fe%tensor_enabled)then')
    flow = flow.replace('ld%rjx_fdtd_ld(:,:,:),ld%rjy_fdtd_ld(:,:,:),ld%rjz_fdtd_ld(:,:,:),', '3,')
    flow = flow.replace('external_current(1,:,:,:), &\n          external_current(2,:,:,:),external_current(3,:,:,:),', '4,')
    flow += '      if(tensor)call overwrite(5)\n'
    flow += section('      if(.not.(early_stencil', '      if(present(step_guard))then')
    flow = flow.replace('fe%flag_save', 'save_fields').replace('fe%flag_lr', 'lr').replace('fe%flag_o_restart', 'restart')
    flow = flow.replace('fe%inc_num', 'incident').replace('fe%tensor_enabled', 'tensor').replace('ld%enabled', 'ld')
    flow = flow.replace("call eh_sendrecv(fs,fe,'e',second_halo)", 'call exchange_all()')
    halo = section('    subroutine electric_halo(', '    end subroutine electric_halo')
    halo = halo.replace('fs%srg_ng', 'one').replace('fs%mg', 'grid')
    for j, name in enumerate(names, 1):
        halo = halo.replace('fe%'+name, f'e(:,:,:,{j})')
    current = section('    subroutine eh_add_curr(', '    end subroutine eh_add_curr')
    for j, name in enumerate(names, 1):
        start = current.index('        fe%'+name+'(ix,iy,iz)=')
        end = current.index('!$omp end parallel', start)
        current = current[:start] + f'        call mark({j},stage)\n' + current[end:]
    hooks = '\n'.join(line for line in current.splitlines() if 'call mark(' in line or 'if(final_current)' in line)
    return ELECTRIC.replace('!FLOW', flow).replace('!HALO', halo).replace('!CURRENT', hooks)


ELECTRIC = """
module electric_mock
 use communication
 use sendrecv_grid
 implicit none
 integer :: iter=1,selected_h(3)
 logical :: save_fields=.false.,lr=.false.,restart=.false.
contains
 subroutine electric(one,grid,e,incident,ld,tensor,overlaps,external_current,second_halo,remaining,step_guard)
   type(s_sendrecv_grid) :: one
   type(s_sendrecv_grid),optional :: second_halo
   type(s_rgrid) :: grid
   real(8) :: e(0:3,0:4,0:5,6)
   real(8),optional :: external_current(:)
   integer :: incident,overlaps,last,component_id,e_faces(3),h_faces(3)
   integer,optional :: remaining
   logical,optional :: step_guard
   integer,parameter :: obs_samp_em=4
   logical :: ld,tensor,pipeline_e,early_stencil,has_external
   last=0
   overlaps=0
   e=-0d0
   words=0
   peak=0
   !FLOW
   selected_h=h_faces
   if(active/=0.or.mod(last,6)/=0)error stop 31
 contains
   !HALO
   end subroutine electric_halo
   subroutine mark(component,stage)
     integer component,stage
     if(component/=mod(last,6)+1)error stop 32
     last=last+1
     if(active>0)overlaps=overlaps+1
     e(1:2,1:3,1:4,component)=stage*10+component
   end subroutine
   subroutine overwrite(stage)
     integer stage,n
     if(active/=0)error stop 33
     do n=1,6
       call mark(n,stage)
     enddo
   end subroutine
   subroutine eh_add_curr(stage,final_current)
     integer stage
     logical final_current
     if(active/=0)error stop 34
     !CURRENT
   end subroutine
   subroutine exchange_all()
     integer n
     do n=1,6,2
       call update_face_pair(one,grid,e(:,:,:,n),e(:,:,:,n+1),second_halo)
     enddo
   end subroutine
 end subroutine
end module
"""


def main():
    root = Path(__file__).resolve().parents[1]
    src = root / 'runtime/sources/solver/src'
    check = [sys.executable, str(root / 'tools/check_forbidden_eigensolvers.py')]
    subprocess.run(check + ['--source-root', src], check=True)
    def read(name):
        return (src / 'common' / name).read_text(encoding='utf-8')
    types = read('structures.f90')
    types = types[types.index('  type s_pcomm_cache'):types.index('  end type s_sendrecv_grid')]
    grid = read('sendrecv_grid.f90').split('  subroutine update_overlap_complex8(')[0]
    grid = grid.replace('  module procedure update_overlap_complex8', '')
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        source = (read('pack_unpack.f90') + '\n' + MOCK + types + '  end type s_sendrecv_grid\nend module\n'
                  + grid + '\nend module\n' + electric_schedule(src)
                  + DRIVER.replace('!INSERT_H_SCHEDULE', magnetic_schedule(src)))
        (work / 'mock.F90').write_text(source, encoding='utf-8')
        def run(*args):
            subprocess.run(args, cwd=work, check=True)
        run(*check, '--source-root', work)
        run('gfortran', '-fcheck=all', '-c', 'mock.F90')
        run(*check, '--object-tree', work)
        run('gfortran', 'mock.o', '-o', 'mock')
        run('./mock')


if __name__ == '__main__':
    main()
