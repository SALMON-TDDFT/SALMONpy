! Explicit spatial/k/orbital redistribution of authenticated ordinary RT checkpoints.
! No Hamiltonian application, SCF or elapsed propagation is performed.
integer(c_int) function sp_tddft_repartition_checkpoint_protocol() bind(C)
 implicit none
 sp_tddft_repartition_checkpoint_protocol=2
end function
integer(c_int) function sp_tddft_handle_repartition_checkpoint(token,path,mode) bind(C)
 implicit none
 integer(c_int64_t),value::token
 character(c_char),intent(in)::path(*)
 integer(c_int),value::mode
 integer::index,status
 call handle_select(token,index,status)
 sp_tddft_handle_repartition_checkpoint=status
 if(status/=0)return
 sp_tddft_handle_repartition_checkpoint=sp_tddft_repartition_checkpoint(path,mode)
 call handle_unselect(index)
end function
integer(c_int) function sp_tddft_repartition_checkpoint(path,mode) bind(C) result(status)
 use parallelization,only:nproc_size_global
 use communication,only:comm_get_max
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
 character(c_char),intent(in)::path(*)
 integer(c_int),value::mode
 type(checkpoint_payload),allocatable::target,donor
 integer,allocatable::coverage_boxes(:,:,:),scalar_boxes(:,:,:)
 character(4096)::filename,part
 character(32)::magic
 character(256)::names(3),expected_names(3)
 character(1)::extra
 integer::u,list_unit,ios,cs,j,count,i,k,header(33),expected(33),codes(4),a(2),b(2),reference_step
 integer::expected_codes(4),lo(7),hi(7),extent,istat,coverage_used,target_lo(5),target_hi(5)
 integer::scalar_used,donor_lo(3),donor_hi(3),dst(4)
 integer(8)::limit,coverage_volume,scalar_volume,max_donors
 real(8)::saved_dt,cell(3,3),input_cval,xc_cval,reference_cval
 logical::flags(4),expected_flags(4),first,opened,scalar_first
 status=1
 if(mode==3.or.mode==4)then
  status=sp_tddft_checkpoint(path,mode)
 return
 endif
 ios=0
 list_unit=0
 if(.not.associated(state))return
 if(mode/=2)ios=1
 if(allocated(state%pending).or.allocated(state%step_saved))ios=14
 if(state%system%nspin/=1.or.yn_spinorbit/='n'.or.yn_md/='n')ios=15
 if(.not.allocated(state%spsi_in%zwf))ios=15
 if(propagator/='middlepoint'.or.trans_longi/='tr'.or.iperiodic/=3)ios=15
 if(projection_option/='no'.or.dm_unfold_option/='no'.or.state%singlescale%flag_use)ios=15
 call comm_get_max(ios,nproc_group_global)
 if(ios/=0)then
  status=ios
 return
 endif
 filename=''
 do i=1,len(filename)
  if(path(i)==c_null_char)exit
  filename(i:i)=path(i)
 enddo
 if(i>len(filename).or.len_trim(filename)==0)ios=1
 allocate(target,stat=istat)
 if(istat/=0)ios=4
 call comm_get_max(ios,nproc_group_global)
 if(ios/=0)then
  status=ios
 return
 endif
 coverage_used=0
 coverage_volume=0_8
 scalar_volume=0_8
 scalar_used=0
 scalar_first=.true.
 dst=[state%info%io_s,state%info%io_e,state%info%ik_s,state%info%ik_e]
 target_lo=[state%mg%is,state%info%io_s,state%info%ik_s]
 target_hi=[state%mg%ie,state%info%io_e,state%info%ik_e]
 call checkpoint_copy(target,.false.)
 ! Bound donor allocations by the global orbital tile, with checked products.
 lo=lbound(state%spsi_in%zwf)
 hi=ubound(state%spsi_in%zwf)
 lo(:3)=state%lg%is_array
 hi(:3)=state%lg%ie_array
 lo(5:6)=1
 hi(5)=state%system%no
 hi(6)=state%system%nk
 limit=1_8
 do i=1,7
  extent=hi(i)-lo(i)+1
  if(extent<1)ios=1
  if(extent>0)then
   if(limit>huge(limit)/int(extent,8))then
    ios=1
   else
    limit=limit*int(extent,8)
   endif
  endif
 enddo
 state%checkpoint_array_limit=max(limit,64_8*(int(nt,8)+1_8),64_8*int(state%system%ngrid,8))
 expected=[4,nproc_size_global,nproc_id_global,nt,state%system%nspin,state%system%no,state%system%nk, &
  state%lg%num,state%mg%is,state%mg%ie,state%mg%is_array,state%mg%ie_array, &
  state%info%io_s,state%info%io_e,state%info%ik_s,state%info%ik_e,state%info%im_s,state%info%im_e, &
  storage_size(1d0),storage_size(1),storage_size((0d0,0d0)),0,0]
 expected_names=[character(256)::xc,xname,cname]
 expected_codes=[state%xc_func%xctype,state%xc_func%ispin]
 expected_flags=[state%xc_func%use_gradient,state%xc_func%use_laplacian, &
  state%xc_func%use_kinetic_energy,state%xc_func%use_current]
 if(ios==0)open(newunit=list_unit,file=trim(filename),status='old',action='read',iostat=ios)
 if(ios==0)read(list_unit,*,iostat=ios)count
 if(ios==0)then
  max_donors=checkpoint_tile_volume([state%lg%is,1,1],[state%lg%ie,state%system%no,state%system%nk])
  if(count<1.or.int(count,8)>max_donors)ios=1
 endif
 if(ios==0)then
  allocate(coverage_boxes(5,2,count),scalar_boxes(3,2,count),stat=istat)
  if(istat/=0)ios=4
 endif
 first=.true.
 reference_step=-1
 reference_cval=0d0
 if(ios==0)then
 do j=1,count
  read(list_unit,'(a)',iostat=ios)part
  if(ios/=0)exit
  allocate(donor,stat=istat)
  if(istat/=0)then
   ios=4
 exit
  endif
  open(newunit=u,file=trim(part),status='old',access='stream',form='unformatted',action='read',iostat=ios)
  opened=ios==0
  if(ios==0)read(u,iostat=ios)magic,header,saved_dt,cell,names,codes,flags,input_cval,xc_cval
  if(ios==0)then
   if(magic/='SALMONPY_TDDFT_NATIVE_V4'.or.header(1)/=expected(1))ios=1
   if(header(2)/=count.or.header(3)/=j-1)ios=1
   if(any(header(4:10)/=expected(4:10)).or.any(header(27:33)/=expected(27:33)))ios=1
   if(any(header(11:13)<state%lg%is).or.any(header(14:16)>state%lg%ie))ios=1
   if(any(header(11:13)>header(14:16)))ios=1
   if(any(header(17:19)>header(11:13)).or.any(header(20:22)<header(14:16)))ios=1
   if(any(header(17:19)<state%lg%is_array).or.any(header(20:22)>state%lg%ie_array))ios=1
   if(header(23)<1.or.header(24)>state%system%no.or.header(23)>header(24))ios=1
   if(header(25)<1.or.header(26)>state%system%nk.or.header(25)>header(26))ios=1
   if(saved_dt/=dt.or.any(cell/=state%system%primitive_a))ios=1
   if(any(names/=expected_names).or.any(codes/=expected_codes).or.any(flags.neqv.expected_flags))ios=1
   if(input_cval/=cval.or..not.ieee_is_finite(xc_cval))ios=1
  endif
  if(ios==0)call checkpoint_io(u,.true.,donor,ios)
  if(ios==0)then
   read(u,iostat=ios)magic
   if(magic/='SALMONPY_TDDFT_COMPLETE_V4')ios=1
   if(ios==0)then
    read(u,iostat=ios)extra
    if(is_iostat_end(ios))then
     ios=0
    else
     ios=1
    endif
   endif
  endif
  if(opened)then
   close(u,iostat=cs)
   if(cs/=0)ios=cs
  endif
  if(ios/=0)exit
  if(first)then
   reference_step=donor%itt
 reference_cval=xc_cval
   call repartition_replicas(target,donor,ios)
  endif
  if(donor%Mit/=state%Mit.or.donor%itt/=reference_step.or.reference_step<state%Mit.or.reference_step>nt)ios=1
  if(xc_cval/=reference_cval)ios=1
  do k=1,5
  do i=1,3
   if(.not.ieee_is_finite(donor%fields(i,k)))ios=1
  enddo
  enddo
  do i=1,3
   if(.not.ieee_is_finite(donor%accepted_A(i)))ios=1
  enddo
  if(.not.first)then
   if(any(donor%fields/=target%fields).or.any(donor%accepted_A/=target%accepted_A))ios=1
  endif
  if(ios/=0)exit
  donor_lo=header(11:13)
  donor_hi=header(14:16)
  if(header(23)==1.and.header(25)==1)then
   call checkpoint_cover_tile(scalar_boxes,scalar_used,scalar_volume,donor_lo,donor_hi, &
    state%mg%is,state%mg%ie,ios)
   call repartition_spatial_fields(target,donor,scalar_first,donor_lo,donor_hi,ios)
   scalar_first=.false.
  endif
  if(ios/=0)exit
  a=[max(header(23),state%info%io_s),max(header(25),state%info%ik_s)]
  b=[min(header(24),state%info%io_e),min(header(26),state%info%ik_e)]
  if(all(a<=b))then
   call checkpoint_cover_tile(coverage_boxes,coverage_used,coverage_volume, &
    [header(11:13),header(23),header(25)],[header(14:16),header(24),header(26)], &
    target_lo,target_hi,ios)
   if(ios/=0)exit
   call repartition_periodic_orbital(target%spsi_in,donor%spsi_in,first,header,ios)
   call repartition_periodic_orbital(target%spsi_out,donor%spsi_out,first,header,ios)
   call repartition_periodic_orbital(target%tpsi,donor%tpsi,first,header,ios)
   if(allocated(target%energy%esp).and.allocated(donor%energy%esp)) &
    target%energy%esp(a(1):b(1),a(2):b(2),:)=donor%energy%esp(a(1):b(1),a(2):b(2),:)
  endif
  if(ios/=0)exit
  first=.false.
 deallocate(donor)
 enddo
 endif
 if(list_unit/=0)then
  close(list_unit,iostat=cs)
  if(cs/=0)ios=cs
 endif
 if(first.or..not.checkpoint_cover_complete(coverage_volume,target_lo,target_hi))ios=1
 if(scalar_first.or..not.checkpoint_cover_complete(scalar_volume,state%mg%is,state%mg%ie))ios=1
 ! IOSTAT end-of-file is negative; a MAX reduction must never erase it.
 if(ios/=0)ios=1
 call comm_get_max(ios,nproc_group_global)
 if(ios/=0)then
  status=ios
 return
 endif
 call move_alloc(target,state%pending)
 state%pending_xc_cval=reference_cval
 status=0
end function

subroutine repartition_replicas(target,donor,ios)
 implicit none
 type(checkpoint_payload),intent(inout)::target
 type(checkpoint_payload),intent(in)::donor
 integer,intent(inout)::ios
 target%noncollinear=donor%noncollinear
 ! Vbox includes global shadow cells; it is replicated, not a local scalar tile.
 target%Vbox=donor%Vbox
 target%energy=donor%energy
 target%fields=donor%fields
 target%worker_A=donor%worker_A
 target%worker_current=donor%worker_current
 target%accepted_A=donor%accepted_A
 target%Mit=donor%Mit
 target%itt=donor%itt
  target%rt%Dp0_e=donor%rt%Dp0_e
  if(allocated(donor%rt%dDp_e))then
   target%rt%dDp_e=donor%rt%dDp_e
  else
   if(allocated(target%rt%dDp_e))deallocate(target%rt%dDp_e)
  endif
  if(allocated(donor%rt%Dp_e))then
   target%rt%Dp_e=donor%rt%Dp_e
  else
   if(allocated(target%rt%Dp_e))deallocate(target%rt%Dp_e)
  endif
  if(allocated(donor%rt%Dp_i))then
   target%rt%Dp_i=donor%rt%Dp_i
  else
   if(allocated(target%rt%Dp_i))deallocate(target%rt%Dp_i)
  endif
  if(allocated(donor%rt%Qp_e))then
   target%rt%Qp_e=donor%rt%Qp_e
  else
   if(allocated(target%rt%Qp_e))deallocate(target%rt%Qp_e)
  endif
  if(allocated(donor%rt%rIe))then
   target%rt%rIe=donor%rt%rIe
  else
   if(allocated(target%rt%rIe))deallocate(target%rt%rIe)
  endif
  if(allocated(donor%rt%curr))then
   target%rt%curr=donor%rt%curr
  else
   if(allocated(target%rt%curr))deallocate(target%rt%curr)
  endif
  if(allocated(donor%rt%E_ext))then
   target%rt%E_ext=donor%rt%E_ext
  else
   if(allocated(target%rt%E_ext))deallocate(target%rt%E_ext)
  endif
  if(allocated(donor%rt%E_ind))then
   target%rt%E_ind=donor%rt%E_ind
  else
   if(allocated(target%rt%E_ind))deallocate(target%rt%E_ind)
  endif
  if(allocated(donor%rt%E_tot))then
   target%rt%E_tot=donor%rt%E_tot
  else
   if(allocated(target%rt%E_tot))deallocate(target%rt%E_tot)
  endif
  if(allocated(donor%rt%Ac_ext))then
   target%rt%Ac_ext=donor%rt%Ac_ext
  else
   if(allocated(target%rt%Ac_ext))deallocate(target%rt%Ac_ext)
  endif
  if(allocated(donor%rt%Ac_ind))then
   target%rt%Ac_ind=donor%rt%Ac_ind
  else
   if(allocated(target%rt%Ac_ind))deallocate(target%rt%Ac_ind)
  endif
  if(allocated(donor%rt%Ac_tot))then
   target%rt%Ac_tot=donor%rt%Ac_tot
  else
   if(allocated(target%rt%Ac_tot))deallocate(target%rt%Ac_tot)
  endif
  if(allocated(donor%rt%zc))then
   target%rt%zc=donor%rt%zc
  else
   if(allocated(target%rt%zc))deallocate(target%rt%zc)
  endif
  target%rt%solid_lmax=donor%rt%solid_lmax
  target%rt%solid_center=donor%rt%solid_center
  target%rt%solid_radius=donor%rt%solid_radius
  if(allocated(donor%rt%solid_coeff))then
   target%rt%solid_coeff=donor%rt%solid_coeff
  else
   if(allocated(target%rt%solid_coeff))deallocate(target%rt%solid_coeff)
  endif
  target%rt%near_lmax=donor%rt%near_lmax
  target%rt%near_index=donor%rt%near_index
  target%rt%near_geometry=donor%rt%near_geometry
  target%rt%near_magnetic=donor%rt%near_magnetic
  target%rt%near_grid_stream=donor%rt%near_grid_stream
  if(allocated(donor%rt%near_Ecoeff))then
   target%rt%near_Ecoeff=donor%rt%near_Ecoeff
  else
   if(allocated(target%rt%near_Ecoeff))deallocate(target%rt%near_Ecoeff)
  endif
  if(allocated(donor%rt%near_Hcoeff))then
   target%rt%near_Hcoeff=donor%rt%near_Hcoeff
  else
   if(allocated(target%rt%near_Hcoeff))deallocate(target%rt%near_Hcoeff)
  endif
  target%rt%near_grid_counts=donor%rt%near_grid_counts
  target%rt%near_grid_origins=donor%rt%near_grid_origins
  target%rt%near_grid_spacing=donor%rt%near_grid_spacing
  target%rt%near_grid_center=donor%rt%near_grid_center
  if(allocated(donor%rt%near_grid_values))then
   target%rt%near_grid_values=donor%rt%near_grid_values
  else
   if(allocated(target%rt%near_grid_values))deallocate(target%rt%near_grid_values)
  endif
   if(allocated(donor%rt%near_projectors))then
   target%rt%near_projectors=donor%rt%near_projectors
  else
   if(allocated(target%rt%near_projectors))deallocate(target%rt%near_projectors)
  endif
  target%rt%near_Ac=donor%rt%near_Ac
  target%rt%near_div=donor%rt%near_div
  target%rt%E_old=donor%rt%E_old
  target%rt%rho0_loaded=donor%rt%rho0_loaded
  target%poisson=state%poisson
  target%poisson%iterVh=donor%poisson%iterVh
end subroutine
subroutine repartition_spatial_fields(target,donor,first,lo,hi,ios)
 type(checkpoint_payload),intent(inout)::target
 type(checkpoint_payload),intent(in)::donor
 logical,intent(in)::first
 integer,intent(in)::lo(3),hi(3)
 integer,intent(inout)::ios
 call checkpoint_merge_scalar(target%rho,donor%rho,first,lo,hi,state%mg,ios)
 call checkpoint_merge_scalar(target%rho_jm,donor%rho_jm,first,lo,hi,state%mg,ios)
 call checkpoint_merge_scalar(target%Vh,donor%Vh,first,lo,hi,state%mg,ios)
 call checkpoint_merge_scalar(target%Vh_stock1,donor%Vh_stock1,first,lo,hi,state%mg,ios)
 call checkpoint_merge_scalar(target%Vh_stock2,donor%Vh_stock2,first,lo,hi,state%mg,ios)
 call checkpoint_merge_scalar(target%Vpsl,donor%Vpsl,first,lo,hi,state%mg,ios)
 call checkpoint_merge_scalar(target%rt%vonf,donor%rt%vonf,first,lo,hi,state%mg,ios)
 call checkpoint_merge_scalar_channels(target%rho_s,donor%rho_s,first,lo,hi,state%mg,ios)
 call checkpoint_merge_scalar_channels(target%V_local,donor%V_local,first,lo,hi,state%mg,ios)
 call checkpoint_merge_scalar_channels(target%Vxc,donor%Vxc,first,lo,hi,state%mg,ios)
 call checkpoint_merge_scalar_channels(target%rt%vloc_t,donor%rt%vloc_t,first,lo,hi,state%mg,ios)
 call checkpoint_merge_scalar_channels(target%rt%vloc_new,donor%rt%vloc_new,first,lo,hi,state%mg,ios)
 call checkpoint_merge_scalar_channels(target%rt%rho0_s,donor%rt%rho0_s,first,lo,hi,state%mg,ios)
 call checkpoint_merge_scalar_history(target%rt%vloc_old,donor%rt%vloc_old,first,lo,hi,state%mg,ios)
 call checkpoint_merge_vector(target%rt%j_e,donor%rt%j_e,first,lo,hi,state%mg,ios)
 if(allocated(donor%poisson%zrhoG_ele))then
  if(any(lbound(donor%poisson%zrhoG_ele)/=lo).or.any(ubound(donor%poisson%zrhoG_ele)/=hi))ios=1
 endif
 call checkpoint_merge_poisson_density(target%poisson,donor%poisson,first,state%lg%num,ios)
end subroutine

subroutine repartition_periodic_orbital(target,donor,first,header,ios)
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 type(s_orbital),intent(inout)::target
 type(s_orbital),intent(in)::donor
 logical,intent(in)::first
 integer,intent(in)::header(33)
 integer,intent(inout)::ios
 integer::expected_lo(7),expected_hi(7),dst(4),x,y,z,o,q,c,m
 if(ios/=0)return
 if(.not.allocated(donor%zwf).or.allocated(donor%rwf))then
  ios=1
  return
 endif
 expected_lo=[header(17:19),1,header(23),header(25),header(27)]
 expected_hi=[header(20:22),header(5),header(24),header(26),header(28)]
 if(any(lbound(donor%zwf)/=expected_lo).or.any(ubound(donor%zwf)/=expected_hi))then
  ios=1
  return
 endif
 do m=expected_lo(7),expected_hi(7)
 do q=expected_lo(6),expected_hi(6)
 do o=expected_lo(5),expected_hi(5)
 do c=expected_lo(4),expected_hi(4)
 do z=header(13),header(16)
 do y=header(12),header(15)
 do x=header(11),header(14)
  if(.not.ieee_is_finite(real(donor%zwf(x,y,z,c,o,q,m),8)))ios=1
  if(.not.ieee_is_finite(aimag(donor%zwf(x,y,z,c,o,q,m))))ios=1
 enddo
 enddo
 enddo
 enddo
 enddo
 enddo
 enddo
 if(ios/=0)return
 dst=[state%info%io_s,state%info%io_e,state%info%ik_s,state%info%ik_e]
 call checkpoint_merge_orbital(target,donor,first,header(11:13),header(14:16), &
  state%mg,state%lg%num,ios,dst,periodic=.true.)
 target%update_zwf_overlap=.true.
end subroutine
