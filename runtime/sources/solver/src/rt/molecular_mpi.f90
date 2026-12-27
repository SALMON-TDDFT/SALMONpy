! Copyright 2026 SALMONpy contributors. Apache-2.0.
#include "config.h"
module salmonpy_molecular_mpi
 use iso_c_binding
 implicit none
 private
 public::sp_molecular_mpi_protocol,sp_molecular_mpi_run
 public::sp_molecular_gs_protocol,sp_molecular_gs_run,sp_molecular_gs_pz_protocol
 ! The blocking molecular entry reserves a dedicated process for one lifetime.
 logical::used=.false.
contains
 integer(c_int) function sp_molecular_mpi_protocol() bind(C) result(version)
  version=0
#ifdef USE_MPI
#ifndef USE_OPENACC
  version=3
#endif
#endif
 end function
 integer(c_int) function sp_molecular_mpi_run(group,transport,controller,path,decomposition) bind(C) result(status)
#ifdef USE_MPI
  use iso_fortran_env,only:output_unit
  use mpi,only:MPI_Initialized,MPI_Finalized,MPI_Comm_size,MPI_Comm_test_inter, &
    MPI_Allreduce,MPI_Bcast,MPI_INTEGER,MPI_MAX,MPI_CHARACTER,MPI_SUCCESS
  use communication,only:comm_attach,comm_detach
  use parallelization,only:setup_parallel
  use math_constants,only:set_math_constants
  use inputoutput,only:read_input
  use salmon_global,only:quiet,yn_symmetry,calc_mode
  use sym_sub,only:read_sw_symmetry
  use timer,only:timer_initialize
  use tddft_worker,only:worker_channel_context,worker_channel_begin,worker_channel_end
#endif
  integer(c_int),value::group,transport,controller
  character(c_char),intent(in)::path(*)
  integer(c_int),intent(in)::decomposition(5)
#ifdef USE_MPI
  type(worker_channel_context),target::channel
  character(4096)::filename,reference
  integer::i,n,size_control,ierr,bad,total,detach_status,reference_decomposition(5)
  logical::initialized,finalized,inter,exists,opened
#endif
  status=15
#if defined(USE_MPI) && !defined(USE_OPENACC)
  call MPI_Initialized(initialized,ierr)
  call MPI_Finalized(finalized,ierr)
  if(.not.initialized.or.finalized)return
  call MPI_Comm_size(group,n,ierr)
  if(ierr/=MPI_SUCCESS)return
  call MPI_Comm_size(transport,size_control,ierr)
  if(ierr/=MPI_SUCCESS)return
  bad=0
  if(used)bad=12
  if(controller<0.or.controller>=size_control)bad=10
  if(any(decomposition<1))bad=10
  if(product(real(decomposition,8))/=real(n,8).or.decomposition(1)/=1)bad=10
  call MPI_Comm_test_inter(group,inter,ierr)
  if(inter.or.ierr/=MPI_SUCCESS)bad=10
  filename=''
  do i=1,len(filename)
   if(path(i)==c_null_char)exit
   filename(i:i)=path(i)
  enddo
  if(i>len(filename).or.len_trim(filename)==0)bad=10
  inquire(file=trim(filename),exist=exists)
  if(.not.exists)bad=10
  inquire(unit=30,opened=opened)
  if(opened)bad=15
  reference=filename;reference_decomposition=decomposition
  call MPI_Bcast(reference,len(reference),MPI_CHARACTER,0,group,ierr)
  call MPI_Bcast(reference_decomposition,5,MPI_INTEGER,0,group,ierr)
  if(reference/=filename.or.any(reference_decomposition/=decomposition))bad=11
  call MPI_Allreduce(bad,total,1,MPI_INTEGER,MPI_MAX,group,ierr)
  status=total
  if(status/=0)return
  call comm_attach(group,ierr)
  if(ierr/=MPI_SUCCESS)then
   status=16;return
  endif
  used=.true.
  channel%transport=transport;channel%controller=controller;channel%decomposition=decomposition
  call worker_channel_begin(channel)
  call set_math_constants
  call setup_parallel
  call read_input(trim(filename))
  calc_mode='RT'
  call read_sw_symmetry(yn_symmetry)
  call timer_initialize
  quiet=.false.
  call main_tddft
  flush(output_unit)
  call worker_channel_end()
  call comm_detach(detach_status)
  status=0
  if(detach_status/=MPI_SUCCESS)status=16
#endif
 end function
 integer(c_int) function sp_molecular_gs_protocol() bind(C) result(version)
  version=0
#if defined(USE_MPI) && defined(USE_HSE) && !defined(USE_OPENACC)
  version=3
#endif
 end function
 integer(c_int) function sp_molecular_gs_pz_protocol() bind(C) result(version)
  version=0
#if defined(USE_MPI) && defined(USE_HSE) && !defined(USE_OPENACC)
  ! Read-only PZ GS import and independently owned E-driven response seeds.
  version=1
#endif
 end function
 integer(c_int) function sp_molecular_gs_run(token,transport,controller) bind(C) result(status)
#if defined(USE_MPI) && defined(USE_HSE) && !defined(USE_OPENACC)
  use mpi,only:MPI_Comm_size,MPI_Comm_rank,MPI_SUCCESS
  use communication,only:comm_is_attached,comm_get_globalinfo,comm_get_max, &
    comm_begin_children,comm_end_children,comm_release_children
  use salmonpy_gs_context,only:gs_seed_from_handle
  use salmonpy_gs_seed,only:s_gs_seed
  use salmonpy_model_inputs,only:s_model_inputs
  use salmon_global,only:theory,yn_restart,yn_self_checkpoint,yn_reset_step_restart, &
    sysname,base_directory,directory_read_data,propagator,trans_longi,yn_predictor_corrector, &
    yn_periodic,spin,yn_spinorbit,xc,n_hamil,calc_mode,quiet
  use tddft_worker,only:worker_channel_context,worker_channel_begin,worker_channel_end, &
    worker_configure,worker_host_requested
  use timer,only:s_timer_context,timer_context_swap,timer_initialize
#endif
  integer(c_int64_t),value::token
  integer(c_int),value::transport,controller
#if defined(USE_MPI) && defined(USE_HSE) && !defined(USE_OPENACC)
  type(s_gs_seed)::seed
  type(s_model_inputs)::host_inputs
  type(s_timer_context)::host_timers
  type(worker_channel_context),target::channel
  integer::group,rank,n,total,ierr,control_size,control_rank,owner,restore_status
  interface
    subroutine main_tddft_from_gs(memory_gs)
      use salmonpy_gs_seed,only:s_gs_seed
      type(s_gs_seed),intent(in)::memory_gs
    end subroutine
  end interface
#endif
  status=15
#if defined(USE_MPI) && defined(USE_HSE) && !defined(USE_OPENACC)
  if(.not.comm_is_attached())return
  call comm_get_globalinfo(group,rank,n)
  status=0
  if(worker_host_requested())status=11
  call MPI_Comm_size(transport,control_size,ierr)
  if(ierr/=MPI_SUCCESS)status=10
  call MPI_Comm_rank(transport,control_rank,ierr)
  if(ierr/=MPI_SUCCESS)status=10
  if(controller<0.or.controller>=control_size.or.controller==control_rank)status=10
  call comm_get_max(status,group)
  if(status/=0)return
  call gs_seed_from_handle(token,seed,status,require_zero_field=.true.)
  call comm_get_max(status,group)
  if(status/=0)return
  if(seed%decomposition(1)/=1.or.product(real(seed%decomposition,8))/=real(n,8))then
    status=11;return
  endif
  call host_inputs%capture()
  call seed%inputs%activate(status)
  if(status==0)then
    if(yn_periodic/='n'.or.spin/='unpolarized'.or.yn_spinorbit/='n')status=11
    if(xc/='pz'.and.xc/='b3lyp'.and.xc/='b3lyp3'.and.xc/='b3lyp5')status=11
  endif
  call comm_get_max(status,group)
  if(status/=0)then
    call host_inputs%activate(restore_status)
    return
  endif
  call timer_context_swap(host_timers)
  call comm_begin_children(owner,status)
  call comm_get_max(status,group)
  if(status/=0)then
    call comm_end_children(owner)
    call comm_release_children(owner)
    call host_inputs%activate(restore_status)
    return
  endif
  channel%transport=transport;channel%controller=controller;channel%decomposition=seed%decomposition
  call worker_channel_begin(channel)
  theory='tddft_pulse';yn_restart='n';yn_self_checkpoint='n';yn_reset_step_restart='n'
  sysname='memory_molecule';base_directory='./';directory_read_data='./no-gs-files/'
  propagator='middlepoint';trans_longi='tr';yn_predictor_corrector='n';n_hamil=4
  call worker_configure()
  calc_mode='RT';quiet=.false.
  call timer_initialize
  call main_tddft_from_gs(seed)
  call worker_channel_end()
  call comm_end_children(owner)
  call comm_release_children(owner)
  call timer_context_swap(host_timers)
  call host_inputs%activate(restore_status)
  status=restore_status
#endif
 end function
end module
