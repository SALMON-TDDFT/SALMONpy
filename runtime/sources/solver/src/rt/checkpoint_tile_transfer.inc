! Shared lossless scalar/orbital transfer; no propagation or interpolation.
subroutine checkpoint_merge_scalar(target,source,first,lo,hi,mg,status)
 type(s_scalar),intent(inout)::target
 type(s_scalar),intent(in)::source
 logical,intent(in)::first
 integer,intent(in)::lo(3),hi(3)
 type(s_rgrid),intent(in)::mg
 integer,intent(inout)::status
 integer::a(3),b(3),istat
 if(status/=0)return
 if(first)then
  if(allocated(target%f))deallocate(target%f)
  if(allocated(source%f))then
   allocate(target%f(mg%is(1):mg%ie(1),mg%is(2):mg%ie(2),mg%is(3):mg%ie(3)),stat=istat)
   if(istat/=0)then
    status=4;return
   endif
   target%f=0d0
  endif
 endif
 if(allocated(target%f).neqv.allocated(source%f))then
  status=11;return
 endif
 if(.not.allocated(source%f))return
 if(any(lbound(source%f)/=lo).or.any(ubound(source%f)/=hi))then
  status=11;return
 endif
 a=max(lo,mg%is);b=min(hi,mg%ie)
 if(all(a<=b))target%f(a(1):b(1),a(2):b(2),a(3):b(3))=source%f(a(1):b(1),a(2):b(2),a(3):b(3))
end subroutine

subroutine checkpoint_merge_orbital(target,source,first,lo,hi,mg,n,status,tile,periodic)
 type(s_orbital),intent(inout)::target
 type(s_orbital),intent(in)::source
 logical,intent(in)::first
 integer,intent(in)::lo(3),hi(3),n(3)
 type(s_rgrid),intent(in)::mg
 integer,intent(inout)::status
 integer,optional,intent(in)::tile(4)
 logical,optional,intent(in)::periodic
 integer::lb(7),ub(7),istat,x,y,z,g(3),c(4)
 if(status/=0)return
 if(first)target%update_zwf_overlap=source%update_zwf_overlap
 if(first)then
  if(allocated(target%rwf))deallocate(target%rwf)
  if(allocated(source%rwf))then
   lb=lbound(source%rwf);ub=ubound(source%rwf)
   lb(:3)=mg%is_array;ub(:3)=mg%ie_array
   if(present(tile))then
    lb(5:6)=tile(1:4:2);ub(5:6)=tile(2:4:2)
   endif
   allocate(target%rwf(lb(1):ub(1),lb(2):ub(2),lb(3):ub(3),lb(4):ub(4), &
    lb(5):ub(5),lb(6):ub(6),lb(7):ub(7)),stat=istat)
   if(istat/=0)then
    status=4;return
   endif
   target%rwf=0d0
  endif
 endif
 if(allocated(target%rwf).neqv.allocated(source%rwf))then
  status=11;return
 endif
 if(allocated(source%rwf))then
  lb=lbound(source%rwf);ub=ubound(source%rwf)
  if(any(lb(:3)>lo).or.any(ub(:3)<hi))then
   status=11;return
  endif
  lb(:3)=mg%is_array;ub(:3)=mg%ie_array
   if(present(tile))then
    lb(5:6)=tile(1:4:2);ub(5:6)=tile(2:4:2)
   endif
  if(any(lb/=lbound(target%rwf)).or.any(ub/=ubound(target%rwf)))then
   status=11;return
  endif
  do z=mg%is_array(3),mg%ie_array(3)
  do y=mg%is_array(2),mg%ie_array(2)
  do x=mg%is_array(1),mg%ie_array(1)
   g=[x,y,z]
   if(present(periodic))then
    if(periodic)g=modulo(g-1,n)+1
   endif
   if(all(g>=lo).and.all(g<=hi))then
    c=[max(lbound(target%rwf,5),lbound(source%rwf,5)), &
       min(ubound(target%rwf,5),ubound(source%rwf,5)), &
       max(lbound(target%rwf,6),lbound(source%rwf,6)), &
       min(ubound(target%rwf,6),ubound(source%rwf,6))]
    if(c(1)<=c(2).and.c(3)<=c(4))target%rwf(x,y,z,:,c(1):c(2),c(3):c(4),:)= &
     source%rwf(g(1),g(2),g(3),:,c(1):c(2),c(3):c(4),:)
   endif
  enddo
  enddo
  enddo
 endif
 if(first)then
  if(allocated(target%zwf))deallocate(target%zwf)
  if(allocated(source%zwf))then
   lb=lbound(source%zwf);ub=ubound(source%zwf)
   lb(:3)=mg%is_array;ub(:3)=mg%ie_array
   if(present(tile))then
    lb(5:6)=tile(1:4:2);ub(5:6)=tile(2:4:2)
   endif
   allocate(target%zwf(lb(1):ub(1),lb(2):ub(2),lb(3):ub(3),lb(4):ub(4), &
    lb(5):ub(5),lb(6):ub(6),lb(7):ub(7)),stat=istat)
   if(istat/=0)then
    status=4;return
   endif
   target%zwf=(0d0,0d0)
  endif
 endif
 if(allocated(target%zwf).neqv.allocated(source%zwf))then
  status=11;return
 endif
 if(allocated(source%zwf))then
  lb=lbound(source%zwf);ub=ubound(source%zwf)
  if(any(lb(:3)>lo).or.any(ub(:3)<hi))then
   status=11;return
  endif
  lb(:3)=mg%is_array;ub(:3)=mg%ie_array
   if(present(tile))then
    lb(5:6)=tile(1:4:2);ub(5:6)=tile(2:4:2)
   endif
  if(any(lb/=lbound(target%zwf)).or.any(ub/=ubound(target%zwf)))then
   status=11;return
  endif
  do z=mg%is_array(3),mg%ie_array(3)
  do y=mg%is_array(2),mg%ie_array(2)
  do x=mg%is_array(1),mg%ie_array(1)
   g=[x,y,z]
   if(present(periodic))then
    if(periodic)g=modulo(g-1,n)+1
   endif
   if(all(g>=lo).and.all(g<=hi))then
    c=[max(lbound(target%zwf,5),lbound(source%zwf,5)), &
       min(ubound(target%zwf,5),ubound(source%zwf,5)), &
       max(lbound(target%zwf,6),lbound(source%zwf,6)), &
       min(ubound(target%zwf,6),ubound(source%zwf,6))]
    if(c(1)<=c(2).and.c(3)<=c(4))target%zwf(x,y,z,:,c(1):c(2),c(3):c(4),:)= &
     source%zwf(g(1),g(2),g(3),:,c(1):c(2),c(3):c(4),:)
   endif
  enddo
  enddo
  enddo
 endif
end subroutine

! Transfer spin channels or predictor/corrector history without changing its bounds.
subroutine checkpoint_merge_scalar_channels(target,source,first,lo,hi,mg,status)
 type(s_scalar),allocatable,intent(inout)::target(:)
 type(s_scalar),allocatable,intent(in)::source(:)
 logical,intent(in)::first
 integer,intent(in)::lo(3),hi(3)
 type(s_rgrid),intent(in)::mg
 integer,intent(inout)::status
 integer::lo_array(1),hi_array(1),istat,i,j
 if(status/=0)return
 if(first)then
  if(allocated(target))deallocate(target)
  if(allocated(source))then
   lo_array=lbound(source)
   hi_array=ubound(source)
   allocate(target(lo_array(1):hi_array(1)),stat=istat)
   if(istat/=0)then
    status=4
    return
   endif
  endif
 endif
 if(allocated(target).neqv.allocated(source))then
  status=11
  return
 endif
 if(.not.allocated(source))return
 lo_array=lbound(source)
 hi_array=ubound(source)
 if(any(lbound(target)/=lo_array).or.any(ubound(target)/=hi_array))then
  status=11
  return
 endif
 do i=lo_array(1),hi_array(1)
  call checkpoint_merge_scalar(target(i),source(i),first,lo,hi,mg,status)
 enddo
end subroutine

! Transfer spin channels or predictor/corrector history without changing its bounds.
subroutine checkpoint_merge_scalar_history(target,source,first,lo,hi,mg,status)
 type(s_scalar),allocatable,intent(inout)::target(:,:)
 type(s_scalar),allocatable,intent(in)::source(:,:)
 logical,intent(in)::first
 integer,intent(in)::lo(3),hi(3)
 type(s_rgrid),intent(in)::mg
 integer,intent(inout)::status
 integer::lo_array(2),hi_array(2),istat,i,j
 if(status/=0)return
 if(first)then
  if(allocated(target))deallocate(target)
  if(allocated(source))then
   lo_array=lbound(source)
   hi_array=ubound(source)
   allocate(target(lo_array(1):hi_array(1),lo_array(2):hi_array(2)),stat=istat)
   if(istat/=0)then
    status=4
    return
   endif
  endif
 endif
 if(allocated(target).neqv.allocated(source))then
  status=11
  return
 endif
 if(.not.allocated(source))return
 lo_array=lbound(source)
 hi_array=ubound(source)
 if(any(lbound(target)/=lo_array).or.any(ubound(target)/=hi_array))then
  status=11
  return
 endif
 do j=lo_array(2),hi_array(2)
 do i=lo_array(1),hi_array(1)
  call checkpoint_merge_scalar(target(i,j),source(i,j),first,lo,hi,mg,status)
 enddo
 enddo
end subroutine

! Coverage is stored as disjoint rectangles, not a grid x orbital x k bitmap.
! Only candidate restoration metadata is changed; a rejected box is not appended.
subroutine checkpoint_cover_tile(boxes,used,filled,lo,hi,target_lo,target_hi,status)
 integer,intent(inout)::boxes(:,:,:),used
 integer(8),intent(inout)::filled
 integer,intent(in)::lo(:),hi(:),target_lo(:),target_hi(:)
 integer,intent(inout)::status
 integer::a(size(lo)),b(size(lo)),i
 integer(8)::volume
 if(status/=0)return
 if(size(hi)/=size(lo).or.size(target_lo)/=size(lo).or.size(target_hi)/=size(lo))then
  status=11
  return
 endif
 if(size(boxes,1)/=size(lo).or.size(boxes,2)/=2.or.used<0.or.used>size(boxes,3))then
  status=11
  return
 endif
 if(any(lo>hi).or.any(target_lo>target_hi))then
  status=11
  return
 endif
 a=max(lo,target_lo)
 b=min(hi,target_hi)
 if(any(a>b))return
 do i=1,used
  if(all(max(a,boxes(:,1,i))<=min(b,boxes(:,2,i))))then
   status=11
   return
  endif
 enddo
 volume=checkpoint_tile_volume(a,b)
 if(volume<=0_8.or.used==size(boxes,3))then
  status=11
  return
 endif
 if(filled<0_8.or.filled>huge(filled)-volume)then
  status=11
  return
 endif
 used=used+1
 boxes(:,1,used)=a
 boxes(:,2,used)=b
 filled=filled+volume
end subroutine

integer(8) function checkpoint_tile_volume(lo,hi) result(volume)
 integer,intent(in)::lo(:),hi(:)
 integer::i
 integer(8)::extent
 volume=0_8
 if(size(lo)/=size(hi).or.size(lo)==0)return
 if(any(lo>hi))return
 volume=1_8
 do i=1,size(lo)
  extent=int(hi(i),8)-int(lo(i),8)+1_8
  if(volume>huge(volume)/extent)then
   volume=0_8
   return
  endif
  volume=volume*extent
 enddo
end function

logical function checkpoint_cover_complete(filled,lo,hi) result(complete)
 integer(8),intent(in)::filled
 integer,intent(in)::lo(:),hi(:)
 integer(8)::volume
 volume=checkpoint_tile_volume(lo,hi)
 complete=volume>0_8.and.filled==volume
end function

! FFT scratch and grid tables belong to the receiving topology. Reciprocal
! electron density is physical state (used by energy/force) and must survive.
! This entry accepts unchanged reciprocal bounds only; spatial remapping is separate.
subroutine checkpoint_restore_poisson_layout(target,source,fresh,status)
 type(s_poisson),intent(inout)::target
 type(s_poisson),intent(in)::source,fresh
 integer,intent(inout)::status
 if(status/=0)return
 if(allocated(source%zrhoG_ele).neqv.allocated(fresh%zrhoG_ele))then
  status=11
  return
 endif
 if(allocated(source%zrhoG_ele))then
  if(any(lbound(source%zrhoG_ele)/=lbound(fresh%zrhoG_ele)).or. &
     any(ubound(source%zrhoG_ele)/=ubound(fresh%zrhoG_ele)))then
   status=11
   return
  endif
 endif
 target=fresh
 target%iterVh=source%iterVh
 if(allocated(source%zrhoG_ele))then
  call checkpoint_merge_poisson_density(target,source,.true.,ubound(source%zrhoG_ele),status)
 endif
end subroutine

! Periodic reciprocal density uses global integer indices, not FFT scratch indices.
! The receiver retains its allocated bounds; coverage is checked by the reader.
subroutine checkpoint_merge_poisson_density(target,source,first,n,status)
 type(s_poisson),intent(inout)::target
 type(s_poisson),intent(in)::source
 logical,intent(in)::first
 integer,intent(in)::n(3)
 integer,intent(inout)::status
 integer::lo(3),hi(3),a(3),b(3)
 if(status/=0)return
 if(allocated(target%zrhoG_ele).neqv.allocated(source%zrhoG_ele))then
  status=11
  return
 endif
 if(.not.allocated(source%zrhoG_ele))return
 lo=lbound(source%zrhoG_ele)
 hi=ubound(source%zrhoG_ele)
 if(any(n<1).or.any(lo<1).or.any(hi>n).or.any(lo>hi))then
  status=11
  return
 endif
 if(any(lbound(target%zrhoG_ele)<1).or.any(ubound(target%zrhoG_ele)>n))then
  status=11
  return
 endif
 a=max(lo,lbound(target%zrhoG_ele))
 b=min(hi,ubound(target%zrhoG_ele))
 if(first)target%zrhoG_ele=(0d0,0d0)
 if(all(a<=b))then
  target%zrhoG_ele(a(1):b(1),a(2):b(2),a(3):b(3))= &
   source%zrhoG_ele(a(1):b(1),a(2):b(2),a(3):b(3))
 endif
end subroutine

subroutine checkpoint_merge_vector(target,source,first,lo,hi,mg,status)
 type(s_vector),intent(inout)::target
 type(s_vector),intent(in)::source
 logical,intent(in)::first
 integer,intent(in)::lo(3),hi(3)
 type(s_rgrid),intent(in)::mg
 integer,intent(inout)::status
 integer::a(3),b(3),istat
 if(status/=0)return
 if(allocated(source%v))then
  if(lbound(source%v,1)/=1.or.ubound(source%v,1)/=3.or. &
     any(lbound(source%v)/=[1,lo]).or.any(ubound(source%v)/=[3,hi]))then
   status=11
   return
  endif
 endif
 if(first)then
  if(allocated(target%v))deallocate(target%v)
  if(allocated(source%v))then
   allocate(target%v(3,mg%is(1):mg%ie(1),mg%is(2):mg%ie(2),mg%is(3):mg%ie(3)),stat=istat)
   if(istat/=0)then
    status=4
    return
   endif
   target%v=0d0
  endif
 endif
 if(allocated(target%v).neqv.allocated(source%v))then
  status=11
  return
 endif
 if(.not.allocated(source%v))return
 a=max(lo,mg%is)
 b=min(hi,mg%ie)
 if(all(a<=b))target%v(:,a(1):b(1),a(2):b(2),a(3):b(3))= &
  source%v(:,a(1):b(1),a(2):b(2),a(3):b(3))
end subroutine

! Dense local-grid rows and globally numbered orbital/factor columns.
subroutine checkpoint_merge_columns(target,source,first,lo,hi,mg,source_tile,target_tile,status)
 complex(8),allocatable,intent(inout)::target(:,:,:)
 complex(8),allocatable,intent(in)::source(:,:,:)
 logical,intent(in)::first
 integer,intent(in)::lo(3),hi(3),source_tile(4),target_tile(4)
 type(s_rgrid),intent(in)::mg
 integer,intent(inout)::status
 integer::a(3),b(3),c(2),x,y,z,j,from,to,istat
 integer(8)::old_rows,new_rows
 if(status/=0)return
 if(any(source_tile(3:4)/=1).or.any(target_tile(3:4)/=1).or. &
    source_tile(1)<1.or.source_tile(2)<source_tile(1).or. &
    target_tile(1)<1.or.target_tile(2)<target_tile(1))then
  status=11;return
 endif
 old_rows=checkpoint_tile_volume(lo,hi)
 new_rows=checkpoint_tile_volume(mg%is,mg%ie)
 if(old_rows<1.or.old_rows>huge(0).or.new_rows<1.or.new_rows>huge(0))then
  status=11;return
 endif
 if(allocated(source))then
  if(any(lbound(source)/=1).or.size(source,1,kind=8)/=old_rows.or. &
     size(source,2)/=source_tile(2)-source_tile(1)+1.or.size(source,3)/=1)then
   status=11;return
  endif
 endif
 if(first)then
  if(allocated(target))deallocate(target)
  if(allocated(source))then
   allocate(target(int(new_rows),target_tile(2)-target_tile(1)+1,1),stat=istat)
   if(istat/=0)then
    status=4;return
   endif
   target=0d0
  endif
 endif
 if(allocated(target).neqv.allocated(source))then
  status=11;return
 endif
 if(.not.allocated(source))return
 if(any(lbound(target)/=1).or.any(shape(target)/=[int(new_rows),target_tile(2)-target_tile(1)+1,1]))then
  status=11;return
 endif
 a=max(lo,mg%is);b=min(hi,mg%ie)
 c=[max(source_tile(1),target_tile(1)),min(source_tile(2),target_tile(2))]
 do j=c(1),c(2)
  do z=a(3),b(3);do y=a(2),b(2);do x=a(1),b(1)
   from=1+x-lo(1)+(hi(1)-lo(1)+1)*((y-lo(2))+(hi(2)-lo(2)+1)*(z-lo(3)))
   to=1+x-mg%is(1)+mg%num(1)*((y-mg%is(2))+mg%num(2)*(z-mg%is(3)))
   target(to,j-target_tile(1)+1,1)=source(from,j-source_tile(1)+1,1)
  enddo;enddo;enddo
 enddo
end subroutine
