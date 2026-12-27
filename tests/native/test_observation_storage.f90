! Standalone input-only probe. No solver, field update or MPI.
program test_observation_storage
  use salmon_global
  implicit none
  integer :: fh,dims(2),ios
  namelist /maxwell/ obs_num_em,obs_loc_em,obs_plane_ene_em,yn_obs_plane_em,yn_obs_plane_integral_em
  open(newunit=fh,status='scratch',action='readwrite',form='formatted')
  write(fh,'(a)') '&observation_storage probe_rows=77952, energy_slots=2 /'
  write(fh,'(a)') '&maxwell obs_num_em=77952, obs_loc_em(77952,:)=1,2,3,'
  write(fh,'(a)') "obs_plane_ene_em(77952,2)=7,yn_obs_plane_em(77952)='y',yn_obs_plane_integral_em(77952)='y' /"
  call read_observation_shape(fh,dims)
  if(any(dims/=[77952,2]))error stop 1
  call allocate_observations(dims,ios)
  if(ios/=0)error stop 2
  read(fh,nml=maxwell,iostat=ios)
  if(ios/=0.or.obs_num_em/=77952)error stop 3
  if(any(obs_loc_em(77952,:)/=[1d0,2d0,3d0]))error stop 4
  if(obs_plane_ene_em(77952,2)/=7d0.or.obs_plane_ene_em(1,1)/=-1d0)error stop 5
  if(yn_obs_plane_em(77952)/='y'.or.yn_obs_plane_integral_em(77952)/='y')error stop 6
  call allocate_observations([0,1],ios)
  if(ios==0)error stop 7
  call allocate_observations([huge(1),100],ios)
  if(ios==0.or.size(obs_loc_em,1)/=77952)error stop 8
  rewind(fh)
  write(fh,'(a)') '&maxwell obs_num_em=200,obs_loc_em(200,2)=5 /'
  call read_observation_shape(fh,dims)
  if(any(dims/=[200,100]))error stop 9
  call allocate_observations(dims,ios)
  if(ios/=0)error stop 10
  read(fh,nml=maxwell,iostat=ios)
  if(ios/=0.or.obs_loc_em(200,2)/=5d0.or.any(yn_obs_plane_em/='n'))error stop 11
  if(any(yn_obs_plane_integral_em/='n').or.any(obs_plane_ene_em/=-1d0))error stop 12
  close(fh)
  print *, 'observation storage PASS'
end program
