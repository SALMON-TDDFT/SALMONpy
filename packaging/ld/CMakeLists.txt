cmake_minimum_required(VERSION 3.20)
project(salmonpy_ld LANGUAGES Fortran)
find_package(Python REQUIRED COMPONENTS Interpreter)
get_filename_component(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
file(STRINGS "${ROOT}/salmonpy/_version.py" PACKAGE_VERSION_LINE REGEX "^__version__ = ")
string(REGEX REPLACE "^__version__ = '([^']+)'.*$" "\\1" PACKAGE_VERSION "${PACKAGE_VERSION_LINE}")

set(CHECKER "${ROOT}/tools/check_forbidden_eigensolvers.py")
# Audit the bundled kernels; the optional runtime is audited after preparation.
foreach(source "${ROOT}/native" "${ROOT}/salmonpy" "${ROOT}/runtime/sources/solver/src")
  execute_process(COMMAND "${Python_EXECUTABLE}" "${CHECKER}" --source-root "${source}"
    RESULT_VARIABLE status)
  if(NOT status EQUAL 0)
    message(FATAL_ERROR "Source prohibition audit failed")
  endif()
endforeach()
execute_process(COMMAND "${Python_EXECUTABLE}" "${ROOT}/tools/check_source_portability.py"
  --root "${ROOT}" RESULT_VARIABLE portability_status)
if(NOT portability_status EQUAL 0)
  message(FATAL_ERROR "Source portability check failed")
endif()
add_custom_target(ld_audit ALL
  COMMAND "${Python_EXECUTABLE}" "${ROOT}/tools/check_source_portability.py" --root "${ROOT}"
  COMMAND "${Python_EXECUTABLE}" "${CHECKER}" --source-root "${ROOT}/native"
  COMMAND "${Python_EXECUTABLE}" "${CHECKER}" --source-root "${ROOT}/salmonpy"
  COMMAND "${Python_EXECUTABLE}" "${CHECKER}" --source-root "${ROOT}/runtime/sources/solver/src")
# The shared LD kernel conditionally includes test-only allocation injection.
set_source_files_properties("${ROOT}/native/lorentz_drude.f90" PROPERTIES Fortran_PREPROCESS ON)
add_library(salmonpy_ld SHARED "${ROOT}/native/thermal_sdm.f90" "${ROOT}/native/thermal_disorder.f90" "${ROOT}/native/macroscopic_fields.f90" "${ROOT}/native/nonuniform_parallel.f90" "${ROOT}/runtime/sources/solver/src/maxwell/fdtd_eh_kernel.f90" "${ROOT}/native/nonuniform_tensor.f90" "${ROOT}/native/nonuniform_tensor_ld.f90" "${ROOT}/native/nonuniform_boundary.f90" "${ROOT}/native/nonuniform_vacuum.f90" "${ROOT}/native/molecular_source_transfer.f90" "${ROOT}/native/self_coulomb.f90" "${ROOT}/native/grid_response.f90" "${ROOT}/native/near_field_coupling.f90" "${ROOT}/native/grid_field.f90" "${ROOT}/native/solid_harmonics.f90" "${ROOT}/native/fdtd_energy.f90" "${ROOT}/native/molecular_feedback.f90" "${ROOT}/native/subpixel_smoothing.f90" "${ROOT}/native/lorentz_drude_tensor.f90" "${ROOT}/native/lorentz_drude_fit.f90" "${ROOT}/salmonpy/convergence_kernel.f90" "${ROOT}/native/band_edge_optics.f90" "${ROOT}/native/critical_point.f90" "${ROOT}/native/lorentz_drude.f90" "${ROOT}/salmonpy/ld_c_api.f90" "${ROOT}/salmonpy/ld_handles.f90"
  "${ROOT}/native/sbe_types.f90" "${ROOT}/native/sbe_velocity_kernel.f90" "${ROOT}/salmonpy/sbe_c_api.f90" "${ROOT}/salmonpy/sbe_handles.f90")
if(APPLE)
  target_link_libraries(salmonpy_ld PRIVATE "-framework Accelerate")
else()
  set(BLA_VENDOR OpenBLAS)
  find_package(BLAS REQUIRED)
  target_link_libraries(salmonpy_ld PRIVATE BLAS::BLAS)
endif()
# Only host-MPI builds link MPI. Portable wheels keep the mpi4py transport.
if(CMAKE_Fortran_COMPILER MATCHES "/(mpifort|mpif90|mpiifort|mpiifx|mpifrtpx)$")
  find_package(MPI REQUIRED COMPONENTS Fortran)
  target_sources(salmonpy_ld PRIVATE "${ROOT}/native/tensor_halo_mpi.f90")
  target_link_libraries(salmonpy_ld PRIVATE MPI::MPI_Fortran)
endif()
# Keep the optional SHA2 instructions confined to one translation unit.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$" AND NOT CMAKE_OSX_ARCHITECTURES MATCHES "x86")
  include(CheckLanguage)
  check_language(C)
  if(CMAKE_C_COMPILER)
    enable_language(C)
    include(CheckCSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_FLAGS "-march=armv8-a+sha2")
    check_c_source_compiles("#include <arm_neon.h>
      int main(void) { uint32x4_t x = vdupq_n_u32(0);
        return vgetq_lane_u32(vsha256hq_u32(x,x,x),0); }" HAVE_CHECKPOINT_SHA2)
    cmake_pop_check_state()
    if(HAVE_CHECKPOINT_SHA2)
      target_sources(salmonpy_ld PRIVATE "${ROOT}/native/checkpoint_sha256.c")
      set_source_files_properties("${ROOT}/native/checkpoint_sha256.c" PROPERTIES
        COMPILE_DEFINITIONS CHECKPOINT_ARM COMPILE_OPTIONS "-march=armv8-a+sha2;-O3")
    endif()
  endif()
endif()
# Opt in only for hybrid jobs with a per-rank OMP_NUM_THREADS budget.
option(SALMONPY_FDTD_OPENMP "Thread coordinate FDTD grid sweeps" OFF)
if(SALMONPY_FDTD_OPENMP)
  set(SALMONPY_FDTD_LIBOMP "" CACHE FILEPATH "Optional LLVM libomp for GNU Fortran")
  if(SALMONPY_FDTD_LIBOMP)
    if(NOT CMAKE_Fortran_COMPILER_ID STREQUAL "GNU" OR NOT EXISTS "${SALMONPY_FDTD_LIBOMP}")
      message(FATAL_ERROR "Explicit libomp requires GNU Fortran and an existing library")
    endif()
    set(_fdtd_flags -fopenmp)
    target_link_libraries(salmonpy_ld PRIVATE "${SALMONPY_FDTD_LIBOMP}")
  else()
    find_package(OpenMP REQUIRED COMPONENTS Fortran)
    separate_arguments(_fdtd_flags NATIVE_COMMAND "${OpenMP_Fortran_FLAGS}")
    target_link_libraries(salmonpy_ld PRIVATE "$<LINK_ONLY:OpenMP::OpenMP_Fortran>")
  endif()
  set_property(SOURCE "${ROOT}/native/nonuniform_vacuum.f90"
    "${ROOT}/runtime/sources/solver/src/maxwell/fdtd_eh_kernel.f90"
    APPEND PROPERTY COMPILE_OPTIONS ${_fdtd_flags})
endif()
add_dependencies(salmonpy_ld ld_audit)
set_target_properties(salmonpy_ld PROPERTIES PREFIX "lib" WINDOWS_EXPORT_ALL_SYMBOLS ON)
add_custom_command(TARGET salmonpy_ld POST_BUILD
  COMMAND "${Python_EXECUTABLE}" "${CHECKER}" --object-tree "${CMAKE_CURRENT_BINARY_DIR}"
  COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/hash_native.py" "$<TARGET_FILE:salmonpy_ld>")
install(TARGETS salmonpy_ld LIBRARY DESTINATION salmonpy/_native RUNTIME DESTINATION salmonpy/_native)
# install(TARGETS) may change RPATH/install names. Hash the installed bytes,
# including staged DESTDIR installs; wheel repair recalculates again if needed.
string(CONFIGURE [[
  set(native_file "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/salmonpy/_native/$<TARGET_FILE_NAME:salmonpy_ld>")
  file(SHA256 "${native_file}" native_sha)
  file(WRITE "${native_file}.sha256" "${native_sha}\n")
  file(WRITE "${native_file}.version" "@PACKAGE_VERSION@\n")
 ]] NATIVE_IDENTITY_INSTALL @ONLY)
install(CODE "${NATIVE_IDENTITY_INSTALL}")
install(FILES "${ROOT}/salmonpy/__init__.py" "${ROOT}/salmonpy/ld.py"
  "${ROOT}/salmonpy/fields.py" "${ROOT}/salmonpy/geometry.py"
  "${ROOT}/salmonpy/aj_observations.py"
  "${ROOT}/salmonpy/check.py"
  "${ROOT}/salmonpy/run_record.py"
  "${ROOT}/salmonpy/_preflight.py"
  "${ROOT}/salmonpy/local_mpi.py"
  "${ROOT}/salmonpy/salmon_vr.py" "${ROOT}/salmonpy/SALMON_VR.md" "${ROOT}/salmonpy/SALMON_VR.en.md" "${ROOT}/salmonpy/doctor.py" "${ROOT}/salmonpy/AGENTS.md" "${ROOT}/salmonpy/manual.py" "${ROOT}/salmonpy/contracts.json" "${ROOT}/salmonpy/ase_calculator.py" "${ROOT}/salmonpy/dft.py" "${ROOT}/salmonpy/ase.py" "${ROOT}/salmonpy/bands.py" "${ROOT}/salmonpy/analysis.py" "${ROOT}/salmonpy/outputs.py" "${ROOT}/salmonpy/fdtd.py" "${ROOT}/salmonpy/crystal.py" "${ROOT}/salmonpy/sbe.py" "${ROOT}/salmonpy/tddft.py"
  "${ROOT}/salmonpy/ASE_CALCULATOR.md" "${ROOT}/salmonpy/ASE_CALCULATOR.en.md" "${ROOT}/salmonpy/DFT.md" "${ROOT}/salmonpy/DFT.en.md" "${ROOT}/salmonpy/ASE.md" "${ROOT}/salmonpy/ASE.en.md" "${ROOT}/salmonpy/BANDS.md" "${ROOT}/salmonpy/BANDS.en.md" "${ROOT}/salmonpy/WORKFLOWS.md" "${ROOT}/salmonpy/OUTPUTS.md" "${ROOT}/salmonpy/OUTPUTS.en.md" "${ROOT}/salmonpy/PACKAGING.md" "${ROOT}/salmonpy/README.md" "${ROOT}/salmonpy/README.en.md" "${ROOT}/salmonpy/AI_USAGE.md" "${ROOT}/salmonpy/INPUT_CONTRACT.md"
  DESTINATION salmonpy)
install(FILES "${ROOT}/salmonpy/WORKFLOWS.ja.md" DESTINATION salmonpy)
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/licenses/" DESTINATION salmonpy/licenses)

install(DIRECTORY "${ROOT}/salmonpy/examples/" DESTINATION salmonpy/examples
  FILES_MATCHING PATTERN "*.py" PATTERN "*.md" PATTERN "__pycache__" EXCLUDE)

install(FILES "${ROOT}/NOTICE" "${ROOT}/LICENSE" "${ROOT}/LICENSE.THIRD-PARTY" DESTINATION salmonpy/licenses)

# Explicit runtime setup must also work from an installed wheel, without Git history.
install(FILES "${ROOT}/salmonpy/runtime.py" "${ROOT}/salmonpy/runtime_catalog.json"
  "${ROOT}/salmonpy/yee-contact-ja.png" "${ROOT}/salmonpy/yee-contact-en.png"
  "${ROOT}/salmonpy/FDTD_MATERIALS.md" "${ROOT}/salmonpy/FDTD_MATERIALS.en.md"
  "${ROOT}/salmonpy/RUNTIME.md" "${ROOT}/salmonpy/RUNTIME.en.md" DESTINATION salmonpy)
install(FILES "${ROOT}/tools/prepare_salmon_runtime.py" "${ROOT}/tools/check_forbidden_eigensolvers.py"
  "${ROOT}/tools/check_source_portability.py"
  DESTINATION salmonpy/_runtime_source/tools)
install(DIRECTORY "${ROOT}/runtime/" DESTINATION salmonpy/_runtime_source/runtime
  PATTERN "__pycache__" EXCLUDE PATTERN "*.pyc" EXCLUDE PATTERN "*.tar.gz" EXCLUDE)
install(DIRECTORY "${ROOT}/native/" DESTINATION salmonpy/_runtime_source/native
  FILES_MATCHING PATTERN "*.f90")

install(FILES "${ROOT}/salmonpy/distributed.py" "${ROOT}/salmonpy/material_response.py"
  "${ROOT}/salmonpy/external_response.py" "${ROOT}/salmonpy/coupling_energy.py"
  "${ROOT}/salmonpy/DISTRIBUTED.md" "${ROOT}/salmonpy/DISTRIBUTED.en.md" DESTINATION salmonpy)
install(FILES "${ROOT}/tools/build_parallel_bridge.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/salmonpy/maxwell.py" "${ROOT}/salmonpy/timing.py" "${ROOT}/salmonpy/FIELDS.md" "${ROOT}/salmonpy/FIELDS.en.md" DESTINATION salmonpy)
install(FILES "${ROOT}/salmonpy/embedded_tddft.py" "${ROOT}/salmonpy/coupled.py" "${ROOT}/salmonpy/coordinate_coupling.py"
  "${ROOT}/salmonpy/_coordinate_planes.py" "${ROOT}/salmonpy/plane_movie.py"
  "${ROOT}/salmonpy/COUPLED.md" "${ROOT}/salmonpy/COUPLED.en.md" DESTINATION salmonpy)
install(FILES "${ROOT}/tools/build_embedded_tddft.py" DESTINATION salmonpy/_runtime_source/tools)

# Fixed starter input, pseudopotential provenance and reference data.
install(DIRECTORY "${ROOT}/salmonpy/examples/si_intro_data/"
  DESTINATION salmonpy/examples/si_intro_data
  FILES_MATCHING PATTERN "*.json" PATTERN "*.dat" PATTERN "*.txt")
install(FILES "${ROOT}/salmonpy/WHEEL.md" "${ROOT}/salmonpy/WHEEL.en.md"
  "${ROOT}/RELEASE_NOTES.md" "${ROOT}/CITATION.cff" DESTINATION salmonpy)
install(DIRECTORY "${ROOT}/tutorials/thin-film/" DESTINATION salmonpy/tutorials/thin-film
  FILES_MATCHING PATTERN "*.md" PATTERN "*.py" PATTERN "*.json" PATTERN "__pycache__" EXCLUDE)
install(FILES "${ROOT}/salmonpy/SI_INTRO.md" "${ROOT}/salmonpy/SI_INTRO.en.md"
  DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/MEMORY.md" "${ROOT}/salmonpy/MEMORY.en.md" "${ROOT}/salmonpy/memory.py" "${ROOT}/salmonpy/_memory_advice.py" "${ROOT}/salmonpy/checkpointing.py" "${ROOT}/salmonpy/_coupled_checkpoint.py" "${ROOT}/salmonpy/_checkpoint_sha.py" "${ROOT}/salmonpy/_native_checkpoint.py" "${ROOT}/salmonpy/CHECKPOINTING.md" "${ROOT}/salmonpy/CHECKPOINTING.en.md" DESTINATION salmonpy)

# Public Python integration contract and in-memory state snapshots.
install(FILES "${ROOT}/salmonpy/_version.py" "${ROOT}/salmonpy/errors.py"
  "${ROOT}/salmonpy/api.py" "${ROOT}/salmonpy/snapshots.py"
  "${ROOT}/salmonpy/API.md" "${ROOT}/salmonpy/API.en.md"
  "${ROOT}/salmonpy/SNAPSHOTS.md" "${ROOT}/salmonpy/SNAPSHOTS.en.md"
  DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/_tddft_checkpoint.py" "${ROOT}/salmonpy/_runtime_capabilities.py" "${ROOT}/salmonpy/_nlcc_reference.json"
  DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/materials.py" "${ROOT}/salmonpy/MATERIALS.md" "${ROOT}/salmonpy/MATERIALS.en.md" DESTINATION salmonpy)

# Preview public C material ABI; only declarations/examples, no implicit plugin build.
install(FILES "${ROOT}/salmonpy/c_material.py" "${ROOT}/salmonpy/C_ABI.md" "${ROOT}/salmonpy/C_ABI.en.md" DESTINATION salmonpy)
install(DIRECTORY "${ROOT}/salmonpy/include/" DESTINATION salmonpy/include
  FILES_MATCHING PATTERN "*.h" PATTERN "*.f90")
install(DIRECTORY "${ROOT}/salmonpy/examples/c_material/" DESTINATION salmonpy/examples/c_material
  FILES_MATCHING PATTERN "*.c" PATTERN "*.cpp" PATTERN "*.f90")
install(FILES "${ROOT}/tools/build_c_material_example.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/salmonpy/_material_handles.py" "${ROOT}/salmonpy/quickstart.py" "${ROOT}/salmonpy/SBE.md" "${ROOT}/salmonpy/SBE.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/LD.md" "${ROOT}/salmonpy/LD.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/gs_archive.py" "${ROOT}/salmonpy/GS_ARCHIVE.md" "${ROOT}/salmonpy/GS_ARCHIVE.en.md" DESTINATION salmonpy)
install(FILES "${ROOT}/salmonpy/include/salmonpy_gs_stream.f90" DESTINATION salmonpy/include)

install(FILES "${ROOT}/salmonpy/gs_native.py" DESTINATION salmonpy)
install(DIRECTORY "${ROOT}/salmonpy/native_adapters/" DESTINATION salmonpy/native_adapters FILES_MATCHING PATTERN "*.f90" PATTERN "*.h")
install(FILES "${ROOT}/tools/build_gs_restart_converter.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/salmonpy/_gs_archive.py" DESTINATION salmonpy)

# Opt-in RT configuration extraction; default pinned runtime remains unchanged.
install(FILES "${ROOT}/tools/prepare_rt_step_config.py" "${ROOT}/tools/test_rt_step_config.py"
  "${ROOT}/tools/test_rt_step_config_runtime.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/tests/native/test_rt_step_config.f90" DESTINATION salmonpy/_runtime_source/tests/native)

# Separate opt-in fast-PR HSE profile; no full solver is bundled.
install(FILES "${ROOT}/tools/prepare_hse_rt_state.py" "${ROOT}/tools/test_hse_rt_state.py"
  "${ROOT}/tools/test_hse_rt_state_runtime.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/tests/native/test_hse_rt_state.f90" DESTINATION salmonpy/_runtime_source/tests/native)

install(FILES "${ROOT}/tools/test_pp_grid_config.py" "${ROOT}/tools/test_kpoint_config.py" "${ROOT}/tools/test_pp_input_config.py" "${ROOT}/tools/test_xc_input_config.py" "${ROOT}/tools/test_pre_scf_state.py" "${ROOT}/tools/test_pre_scf_runtime.py" "${ROOT}/tools/test_gs_lifecycle.py" "${ROOT}/tools/test_gs_occupation_runtime.py" "${ROOT}/tools/test_occupation_inputs.py" "${ROOT}/tools/test_cell_config.py" "${ROOT}/tools/test_grid_config.py" "${ROOT}/tools/test_owned_workspaces.py" "${ROOT}/tools/test_tddft_contexts.py" "${ROOT}/tools/test_hse_explicit_state.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/tests/native/test_hse_explicit_state.f90" DESTINATION salmonpy/_runtime_source/tests/native)

install(FILES "${ROOT}/tests/native/test_pp_grid_config.f90" "${ROOT}/tests/native/test_kpoint_config.f90" "${ROOT}/tests/native/test_pp_input_config.f90" "${ROOT}/tests/native/test_xc_input_config.f90" "${ROOT}/tests/native/test_pre_scf_state.f90" "${ROOT}/tests/native/test_gs_lifecycle.f90" "${ROOT}/tests/native/test_occupation_inputs.f90" "${ROOT}/tests/native/test_dip_occupation_inputs.f90" "${ROOT}/tests/native/test_cell_config.f90" "${ROOT}/tests/native/test_grid_config.f90" "${ROOT}/tests/native/test_owned_workspaces.f90" "${ROOT}/tests/native/test_tddft_contexts.f90" "${ROOT}/tests/native/test_hse_native_resources.f90" "${ROOT}/tests/native/test_hse_resource_context.f90" DESTINATION salmonpy/_runtime_source/tests/native)

install(FILES "${ROOT}/tools/runtime_sources.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/salmonpy/config.py" "${ROOT}/salmonpy/CONFIG.md" "${ROOT}/salmonpy/CONFIG.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/preparation.py" "${ROOT}/salmonpy/PREPARATION.md" "${ROOT}/salmonpy/PREPARATION.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/structure.py" "${ROOT}/salmonpy/STRUCTURE.md" "${ROOT}/salmonpy/STRUCTURE.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/builtin_materials.py" "${ROOT}/salmonpy/BUILTIN_MATERIALS.md" "${ROOT}/salmonpy/BUILTIN_MATERIALS.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/DFT_CONFIG.md" "${ROOT}/salmonpy/DFT_CONFIG.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/initial_states.py" "${ROOT}/salmonpy/INITIAL_STATES.md" "${ROOT}/salmonpy/INITIAL_STATES.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/point_runs.py" "${ROOT}/salmonpy/POINT_RUNS.md" "${ROOT}/salmonpy/POINT_RUNS.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/MPI_IDENTITY.md" "${ROOT}/salmonpy/MPI_IDENTITY.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/RECORDED_MATERIALS.md" "${ROOT}/salmonpy/RECORDED_MATERIALS.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/CONFIGURED_NATIVE.md" "${ROOT}/salmonpy/CONFIGURED_NATIVE.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/_point_checkpoint.py" "${ROOT}/salmonpy/POINT_CHECKPOINTS.md" "${ROOT}/salmonpy/POINT_CHECKPOINTS.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/field_input.py" "${ROOT}/salmonpy/FIELD_INPUT.md" "${ROOT}/salmonpy/FIELD_INPUT.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/dipole_source.py" "${ROOT}/salmonpy/DIPOLE_RADIATION.md" "${ROOT}/salmonpy/DIPOLE_RADIATION.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/isolated_tddft.py" "${ROOT}/salmonpy/ISOLATED_TDDFT.md" "${ROOT}/salmonpy/ISOLATED_TDDFT.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/field_sampling.py" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/layers.py" DESTINATION salmonpy)
install(FILES "${ROOT}/salmonpy/examples/mixed_layers.json" DESTINATION salmonpy/examples)

# Fast-PR HSE direct numerical checkpoint regression, explicitly built only.
install(FILES "${ROOT}/tools/test_hse_direct_checkpoint.py" "${ROOT}/tools/test_fast_hse_mpi_checkpoint.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/tests/native/test_hse_direct_checkpoint.f90" DESTINATION salmonpy/_runtime_source/tests/native)

# Explicit process-isolated fast-PR HSE material adapter and worker sources.
install(FILES "${ROOT}/salmonpy/_exchange_estimate.py" "${ROOT}/salmonpy/_hybrid_preflight.py" "${ROOT}/salmonpy/fast_hse.py" "${ROOT}/salmonpy/fast_hse_mpi.py" DESTINATION salmonpy)
install(FILES "${ROOT}/salmonpy/examples/mixed_hse_layers.json" DESTINATION salmonpy/examples)
install(FILES "${ROOT}/tools/build_fast_hse_worker.py" "${ROOT}/tools/build_fast_hse_mpi.py" "${ROOT}/tools/prepare_fast_hse_coupled_fixture.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/tools/test_native_tddft_admission_mpi.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/tools/test_mixed_scaling.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/tools/test_tddft_deep_recovery_mpi.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/tools/test_fast_hse_deep_recovery_mpi.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/tools/test_eh_deep_recovery_mpi.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/salmonpy/stepping.py" "${ROOT}/salmonpy/STEPPING.md" "${ROOT}/salmonpy/STEPPING.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/native_steps.py" "${ROOT}/salmonpy/NATIVE_STEPPING.md" "${ROOT}/salmonpy/NATIVE_STEPPING.en.md" DESTINATION salmonpy)
install(FILES "${ROOT}/salmonpy/examples/mixed_tddft_hse_layers.json" DESTINATION salmonpy/examples)
install(FILES "${ROOT}/tools/test_native_protected_step_mpi.py" "${ROOT}/tools/test_native_step_admission_mpi.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/salmonpy/examples/mixed_multipoint_layers.json" DESTINATION salmonpy/examples)

install(FILES "${ROOT}/tests/native/test_ion_initialization.f90" DESTINATION salmonpy/_runtime_source/tests/native)

install(FILES "${ROOT}/tests/native/test_orbital_initialization.f90" DESTINATION salmonpy/_runtime_source/tests/native)

install(FILES "${ROOT}/tests/native/test_hse_symmetry_resources.f90" DESTINATION salmonpy/_runtime_source/tests/native)
install(FILES "${ROOT}/tests/native/test_hse_symmetry_field.f90" DESTINATION salmonpy/_runtime_source/tests/native)
install(FILES "${ROOT}/tests/native/test_hse_symmetry_checkpoint.f90" DESTINATION salmonpy/_runtime_source/tests/native)
install(FILES "${ROOT}/tests/native/test_hse_symmetry_tddft.f90" DESTINATION salmonpy/_runtime_source/tests/native)
install(FILES "${ROOT}/tools/prepare_fast_hse_symmetry_fixture.py" "${ROOT}/tools/test_fast_hse_symmetry_tddft.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/tools/test_fast_hse_symmetry_mpi.py" "${ROOT}/tools/probe_hse_low_gradient.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/salmonpy/FAST_HSE_SYMMETRY.md" "${ROOT}/salmonpy/FAST_HSE_SYMMETRY.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/tools/test_hse_low_gradient.py" "${ROOT}/tools/test_fast_hse_low_gradient_mpi.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/tests/native/test_hse_low_gradient.f90" DESTINATION salmonpy/_runtime_source/tests/native)

install(FILES "${ROOT}/salmonpy/_hse_geometry.py" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/_hse_assets.py" DESTINATION salmonpy)

install(FILES "${ROOT}/tools/test_fast_hse_general_cell_mpi.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/tools/test_fast_hse_symmetry_history_mpi.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/tests/native/test_hse_context_owners.f90" "${ROOT}/tests/native/test_step_output_owners.f90" DESTINATION salmonpy/_runtime_source/tests/native)
install(FILES "${ROOT}/tools/test_fast_hse_context_owners_mpi.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/tests/native/test_tddft_output_close.f90" DESTINATION salmonpy/_runtime_source/tests/native)

install(FILES "${ROOT}/tools/test_fast_hse_handles_mpi.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/salmonpy/examples/native_fast_hse_handles.c" DESTINATION salmonpy/examples)

install(FILES "${ROOT}/salmonpy/NATIVE_HANDLES.md" "${ROOT}/salmonpy/NATIVE_HANDLES.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/_shared_hse.py" DESTINATION salmonpy)
install(FILES "${ROOT}/tools/test_shared_hse_mpi.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/salmonpy/SHARED_HSE.md" "${ROOT}/salmonpy/SHARED_HSE.en.md" DESTINATION salmonpy)
install(FILES "${ROOT}/salmonpy/examples/mixed_shared_hse_layers.json" "${ROOT}/salmonpy/examples/mixed_shared_tddft_hse_layers.json" DESTINATION salmonpy/examples)
install(FILES "${ROOT}/tools/test_shared_mixed_restore_mpi.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/tools/test_shared_symmetry_hse_mpi.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/tools/test_hse_mpi_resource_owners.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/tools/test_tddft_mpi_resource_owner.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/salmonpy/STANDARD_HANDLES.md" "${ROOT}/salmonpy/STANDARD_HANDLES.en.md" DESTINATION salmonpy)
install(FILES "${ROOT}/salmonpy/native_adapters/standard_tddft_handles.h" DESTINATION salmonpy/native_adapters)
install(FILES "${ROOT}/tools/test_standard_tddft_handles_mpi.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/salmonpy/_shared_tddft.py" "${ROOT}/salmonpy/_native_group.py" DESTINATION salmonpy)
install(FILES "${ROOT}/salmonpy/examples/mixed_shared_tddft_layers.json" "${ROOT}/salmonpy/examples/mixed_shared_tddft_hse_both_layers.json" DESTINATION salmonpy/examples)
install(FILES "${ROOT}/tools/test_python_shared_tddft_mpi.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/salmonpy/SHARED_TDDFT.md" "${ROOT}/salmonpy/SHARED_TDDFT.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/examples/_tddft_materials.py" DESTINATION salmonpy/examples)

install(FILES "${ROOT}/salmonpy/examples/mixed_distinct_tddft_layers.json" "${ROOT}/salmonpy/examples/distinct_tddft_materials.json" DESTINATION salmonpy/examples)

install(FILES "${ROOT}/tools/test_model_input_ownership.py" "${ROOT}/tools/test_standard_checkpoint_finite_mpi.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/tests/native/test_model_inputs.f90" DESTINATION salmonpy/_runtime_source/tests/native)

install(FILES "${ROOT}/tools/test_parser_ownership.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/tests/native/test_parser_ownership.f90" DESTINATION salmonpy/_runtime_source/tests/native)

install(FILES "${ROOT}/salmonpy/_tddft_registry.py" "${ROOT}/salmonpy/TDDFT_REGISTRY.md" "${ROOT}/salmonpy/TDDFT_REGISTRY.en.md" DESTINATION salmonpy)
install(FILES "${ROOT}/salmonpy/native_adapters/standard_tddft_models.h" DESTINATION salmonpy/native_adapters)
install(FILES "${ROOT}/tools/test_heterogeneous_tddft_mpi.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/salmonpy/examples/tddft_models.py" DESTINATION salmonpy/examples)

install(FILES "${ROOT}/salmonpy/examples/mixed_tddft_model_groups.json" DESTINATION salmonpy/examples)

install(FILES "${ROOT}/tools/test_standard_gs_models.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/tests/native/test_gs_model.f90" DESTINATION salmonpy/_runtime_source/tests/native)

install(FILES "${ROOT}/salmonpy/native_gs.py" "${ROOT}/salmonpy/gs_input.py" "${ROOT}/salmonpy/_gs_tddft.py" "${ROOT}/salmonpy/NATIVE_GS.md" "${ROOT}/salmonpy/NATIVE_GS.en.md" DESTINATION salmonpy)
install(FILES "${ROOT}/salmonpy/examples/retained_gs.py" "${ROOT}/salmonpy/examples/memory_gs.py" DESTINATION salmonpy/examples)
install(FILES "${ROOT}/salmonpy/native_adapters/standard_gs.h" DESTINATION salmonpy/native_adapters)
install(FILES "${ROOT}/tools/test_retained_gs_mpi.py" "${ROOT}/tools/test_retained_gs_archive_mpi.py" "${ROOT}/tools/test_memory_gs_mpi.py" "${ROOT}/tools/test_portable_retained_gs_mpi.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/salmonpy/_hse_registry.py" DESTINATION salmonpy)

install(FILES "${ROOT}/tools/test_hse_registry_mpi.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/salmonpy/examples/mixed_hse_models.py" "${ROOT}/salmonpy/examples/mixed_hse_models_layers.json" "${ROOT}/salmonpy/examples/mixed_hse_models_inputs.json" DESTINATION salmonpy/examples)

install(FILES "${ROOT}/tools/test_scf_progress.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/tests/native/test_scf_progress.f90" "${ROOT}/tests/native/test_scf_convergence.f90" DESTINATION salmonpy/_runtime_source/tests/native)

install(FILES "${ROOT}/salmonpy/convergence.py" "${ROOT}/salmonpy/CONVERGENCE.md" "${ROOT}/salmonpy/CONVERGENCE.en.md" DESTINATION salmonpy)
install(FILES "${ROOT}/salmonpy/convergence_kernel.f90" DESTINATION salmonpy/_runtime_source/salmonpy)

install(FILES "${ROOT}/tools/test_symmetry_force_units.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/tools/test_scf_live_resume_mpi.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/tools/generate_scf_disk_io.py" "${ROOT}/tools/test_scf_disk_restart.py" DESTINATION salmonpy/_runtime_source/tools)

# One authoritative source-version compatibility catalog, also available to SDK checks.
install(FILES "${ROOT}/salmonpy/scf_compatibility.json" DESTINATION salmonpy)
install(FILES "${ROOT}/salmonpy/scf_compatibility.json" DESTINATION salmonpy/_runtime_source/salmonpy)


install(FILES "${ROOT}/tools/test_timer_context.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/tests/native/test_timer_context.f90" DESTINATION salmonpy/_runtime_source/tests/native)

install(FILES "${ROOT}/tools/test_em_restart_read.py" "${ROOT}/tools/test_em_restart_save.py" "${ROOT}/tools/test_io_ownership.py" "${ROOT}/tools/prepare_pz_state_fixture.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/tests/native/test_em_restart_read.f90" "${ROOT}/tests/native/test_io_ownership.f90" "${ROOT}/tests/native/test_native_protocol.c" "${ROOT}/tests/native/test_native_state.c" "${ROOT}/tests/native/test_native_state.f90" DESTINATION salmonpy/_runtime_source/tests/native)

install(FILES "${ROOT}/tests/native/test_directory_context.f90" DESTINATION salmonpy/_runtime_source/tests/native)

install(FILES "${ROOT}/tools/test_fdtd_periodic.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/tests/native/test_fdtd_fresnel.c" DESTINATION salmonpy/_runtime_source/tests/native)

install(FILES "${ROOT}/salmonpy/examples/pz_host_gs.inp" DESTINATION salmonpy/examples)

# Pinned, explicitly CC0 optical measurements and derived candidate coefficients.
install(FILES "${ROOT}/salmonpy/optical_materials.py"
  "${ROOT}/salmonpy/OPTICAL_DATA.md" "${ROOT}/salmonpy/OPTICAL_DATA.en.md" DESTINATION salmonpy)
install(DIRECTORY "${ROOT}/salmonpy/optical_data/" DESTINATION salmonpy/optical_data
  FILES_MATCHING PATTERN "*.json" PATTERN "*.yml" PATTERN "*.txt" PATTERN "*.md" PATTERN "*.csv")
install(FILES "${ROOT}/tools/fit_optical_materials.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/salmonpy/subpixel.py" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/OPTICAL_CORRECTION.md" "${ROOT}/salmonpy/OPTICAL_CORRECTION.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/OPTICAL_TRAJECTORIES.md" "${ROOT}/salmonpy/OPTICAL_TRAJECTORIES.en.md" DESTINATION salmonpy)

# Small, explicit GS-free coordinate initialization regression from installed SDK.
install(FILES "${ROOT}/tools/test_fdtd_coordinates.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/tests/native/test_fdtd_coordinates.f90" DESTINATION salmonpy/_runtime_source/tests/native)

install(FILES "${ROOT}/salmonpy/gs_initial_guess.py" DESTINATION salmonpy)

install(FILES "${ROOT}/tools/test_molecular_feedback_mpi.py" "${ROOT}/tools/test_molecular_feedback_schedule.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/salmonpy/pseudopotentials.py" "${ROOT}/salmonpy/PSEUDOPOTENTIALS.md" "${ROOT}/salmonpy/PSEUDOPOTENTIALS.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/pseudopotential_catalog.json" DESTINATION salmonpy)

# Explicit short SOC smoke tools reuse an already audited Libxc runtime.
install(FILES "${ROOT}/tools/test_nickel_scf_mpi.py" "${ROOT}/tools/test_nickel_scf_disk.py" "${ROOT}/tools/test_nickel_tddft_mpi.py" "${ROOT}/tools/test_nickel_tddft_disk.py" "${ROOT}/tools/test_nickel_tddft_retry.py" "${ROOT}/tools/validate_soc_material.py" "${ROOT}/tools/test_nickel_soc.py" "${ROOT}/tools/run_nlcc_native_tests.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/tests/runtime/test_nickel_soc.f90" "${ROOT}/tests/runtime/test_soc_resources.f90" DESTINATION salmonpy/_runtime_source/tests/runtime)

install(FILES "${ROOT}/salmonpy/NICKEL_SOC.md" "${ROOT}/salmonpy/NICKEL_SOC.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/near_field.py" DESTINATION salmonpy)

# Explicit charge-density/component-current validation tools; no physical CI job.
install(FILES "${ROOT}/tools/test_charge_density_readout.py" "${ROOT}/tools/test_electric_edges_mpi.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/tests/runtime/test_electric_path_response.f90" DESTINATION salmonpy/_runtime_source/tests/runtime)

install(FILES "${ROOT}/tools/test_grid_field_stream.py" "${ROOT}/tools/test_grid_feedback_mpi.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/tools/test_orbital_magnetic_response.py" DESTINATION salmonpy/_runtime_source/tools)

# Manual half-step audit; never executed as a required material-physics CI test.
install(FILES "${ROOT}/tools/test_molecular_timing_mpi.py" DESTINATION salmonpy/_runtime_source/tools)

# Manual frozen-state current/energy audit; not a required material-physics CI job.
install(FILES "${ROOT}/tools/test_endpoint_observables_mpi.py" DESTINATION salmonpy/_runtime_source/tools)

# Explicit coupled timestep study; no required real-material CI calculation.
install(FILES "${ROOT}/tools/test_coupled_timestep_mpi.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/tests/native/test_coupled_timestep.f90" DESTINATION salmonpy/_runtime_source/tests/native)

# GS-free polarization/self-Coulomb reference check, explicitly invoked.
install(FILES "${ROOT}/tools/test_self_coulomb.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/tests/native/test_self_coulomb.f90" DESTINATION salmonpy/_runtime_source/tests/native)
install(FILES "${ROOT}/tools/test_self_coulomb_fdtd.py" DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/tests/native/self_coulomb_vacuum.f90" DESTINATION salmonpy/_runtime_source/tests/native)

# Explicit, manual real-molecule variational validation (no CI calculation).
install(FILES "${ROOT}/tools/test_molecular_variational.py"
 "${ROOT}/tools/isolated_worker_driver.py" "${ROOT}/tools/test_isolated_reference.py"
 DESTINATION salmonpy/_runtime_source/tools)
install(FILES "${ROOT}/tests/native/molecular_variational.f90"
 DESTINATION salmonpy/_runtime_source/tests/native)

install(FILES "${ROOT}/tests/native/test_molecular_transfer.f90" DESTINATION salmonpy/_runtime_source/tests/native)

install(FILES "${ROOT}/tools/test_molecular_public.py" DESTINATION salmonpy/_runtime_source/tools)

install(FILES "${ROOT}/tools/scan_tip_near_field.py" DESTINATION salmonpy/_runtime_source/tools)

# Editable conditions shared by runnable Python examples.
install(DIRECTORY "${ROOT}/salmonpy/examples/inputs/" DESTINATION salmonpy/examples/inputs FILES_MATCHING PATTERN "*.json")

# One canonical Skill directory, included byte-for-byte with this package version.
install(FILES "${ROOT}/salmonpy/skill.py" DESTINATION salmonpy)
install(DIRECTORY "${ROOT}/skills/salmonpy-optics-research" DESTINATION salmonpy/skills)

install(FILES "${ROOT}/salmonpy/examples/molecular_scf.py" DESTINATION salmonpy/examples)

install(FILES "${ROOT}/salmonpy/thermal_disorder.py"
  "${ROOT}/salmonpy/THERMAL_DISORDER.md" "${ROOT}/salmonpy/THERMAL_DISORDER.en.md" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/qe_phonons.py" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/_qe_execution.py" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/_qe_phonon_import.py" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/disordered_response.py" DESTINATION salmonpy)

# Site-edited batch examples are data; no automatic submission.
install(DIRECTORY "${ROOT}/salmonpy/examples/jobs/" DESTINATION salmonpy/examples/jobs
  FILES_MATCHING PATTERN "*.slurm")

install(FILES "${ROOT}/salmonpy/mpi_batch.py" DESTINATION salmonpy)
install(FILES "${ROOT}/salmonpy/examples/structure_batch_mpi.py" DESTINATION salmonpy/examples)

install(FILES "${ROOT}/salmonpy/batch_tddft.py" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/examples/prepare_tddft_batch.py" DESTINATION salmonpy/examples)
install(FILES "${ROOT}/salmonpy/examples/plot_tddft_batch.py" DESTINATION salmonpy/examples)
install(FILES "${ROOT}/salmonpy/batch_molecular.py" DESTINATION salmonpy)
install(FILES "${ROOT}/salmonpy/examples/prepare_molecular_batch.py" DESTINATION salmonpy/examples)

install(FILES
  "${ROOT}/salmonpy/SAMPLE_MIXED_FDTD.md" "${ROOT}/salmonpy/SAMPLE_MIXED_FDTD.en.md"
  "${ROOT}/salmonpy/SAMPLE_NEAR_FIELD_MOLECULE.md" "${ROOT}/salmonpy/SAMPLE_NEAR_FIELD_MOLECULE.en.md"
  DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/critical_point.py" "${ROOT}/salmonpy/critical_point_fit.py" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/band_edge.py" "${ROOT}/salmonpy/optical_fit.py" DESTINATION salmonpy)

# Coupled responses and checkpoint metadata are used by the installed public APIs.
install(FILES
  "${ROOT}/salmonpy/_checkpoint_inventory.py"
  "${ROOT}/salmonpy/_checkpoint_frames.py"
  "${ROOT}/salmonpy/_direct_response.py"
  "${ROOT}/salmonpy/_point_timing.py"
  DESTINATION salmonpy)

# Runtime support for the research harness and shared HSE.
install(FILES
  "${ROOT}/salmonpy/_hse_allocation_record.py"
  "${ROOT}/salmonpy/_hse_quarantine.py"
  "${ROOT}/salmonpy/research_boundary.py"
  "${ROOT}/salmonpy/research_checkpoint_commit.py"
  "${ROOT}/salmonpy/research_hse_supervision.py"
  "${ROOT}/salmonpy/research_ingress.py"
  "${ROOT}/salmonpy/research_job_authority.py"
  "${ROOT}/salmonpy/research_loader_cache.py"
  "${ROOT}/salmonpy/research_loader_probe.py"
  "${ROOT}/salmonpy/research_loader_regions.py"
  "${ROOT}/salmonpy/research_os_writers.py"
  "${ROOT}/salmonpy/research_path_permissions.py"
  "${ROOT}/salmonpy/research_rank_inventory.py"
  "${ROOT}/salmonpy/research_runtime_files.py"
  "${ROOT}/salmonpy/research_save_journal.py"
  "${ROOT}/salmonpy/research_sealing.py"
  "${ROOT}/salmonpy/research_start_context.py"
  "${ROOT}/salmonpy/research_worker_image.py"
  "${ROOT}/salmonpy/research_writer_releases.py"
  DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/RESEARCH_WORKFLOWS.md" "${ROOT}/salmonpy/RESEARCH_WORKFLOWS.en.md" DESTINATION salmonpy)

install(DIRECTORY "${ROOT}/salmonpy/manual_catalog/" DESTINATION salmonpy/manual_catalog)
install(DIRECTORY "${ROOT}/salmonpy/docs/" DESTINATION salmonpy/docs FILES_MATCHING PATTERN "*.md")

# Explicit external light/matter connection; MDI remains an optional dependency.
install(FILES "${ROOT}/salmonpy/lmc.py" "${ROOT}/salmonpy/_lmc.py"
  "${ROOT}/salmonpy/_lmc_checkpoint.py"
  DESTINATION salmonpy)
install(FILES "${ROOT}/salmonpy/LMC.md" "${ROOT}/salmonpy/LMC.en.md" DESTINATION salmonpy)
install(FILES
  "${ROOT}/tools/test_lmc_preparation.py" "${ROOT}/tools/test_lmc_broker_mpi.py"
  "${ROOT}/tools/test_lmc_response_mpi.py" "${ROOT}/tools/test_lmc_wire_tcp.py"
  "${ROOT}/tools/test_lmc_mdi_mpi.py" "${ROOT}/tools/test_lmc_checkpoint_tcp.py"
  "${ROOT}/tools/test_lmc_checkpoint_mpi.py" "${ROOT}/tools/test_lmc_coupled_checkpoint_mpi.py"
  DESTINATION salmonpy/_runtime_source/tools)

# Optional external solver integration and offline record readers.
install(FILES
  "${ROOT}/salmonpy/_external_records.py"
  "${ROOT}/salmonpy/external_gs.py"
  "${ROOT}/salmonpy/external_runtime.py"
  "${ROOT}/salmonpy/exciting_live.py"
  "${ROOT}/salmonpy/research_external.py"
  DESTINATION salmonpy)

# Research preparation and the optional operator-confirmed Slurm adapter.
install(FILES "${ROOT}/salmonpy/research.py" "${ROOT}/salmonpy/research_slurm.py"
  "${ROOT}/salmonpy/research_scheduler.py"
  "${ROOT}/salmonpy/RESEARCH_HARNESS.md" "${ROOT}/salmonpy/RESEARCH_HARNESS.en.md"
  DESTINATION salmonpy)

# Host request inspection and accounting are optional; neither launches jobs.
install(FILES "${ROOT}/salmonpy/research_host.py" "${ROOT}/salmonpy/research_attempts.py"
  "${ROOT}/salmonpy/research_process.py" "${ROOT}/salmonpy/research_observations.py"
  "${ROOT}/salmonpy/research_review.py" "${ROOT}/salmonpy/research_report.py"
  "${ROOT}/salmonpy/research_gs.py"
  "${ROOT}/salmonpy/research_gs_review.py"
  "${ROOT}/salmonpy/_research_native_gs.py"
  DESTINATION salmonpy)

# Offline notebook, saved-series comparison, and failure handoffs.
install(FILES "${ROOT}/salmonpy/session_notes.py" "${ROOT}/salmonpy/session_series.py"
  "${ROOT}/salmonpy/session_failure.py" DESTINATION salmonpy)

# Postprocessing only; use the existing FFT implementation.
install(FILES "${ROOT}/salmonpy/_convergence_spectra.py" DESTINATION salmonpy)

install(FILES "${ROOT}/salmonpy/crystal_symmetry.py" DESTINATION salmonpy)
install(DIRECTORY "${ROOT}/salmonpy/symmetry_data/" DESTINATION salmonpy/symmetry_data
        FILES_MATCHING PATTERN "*.dat" PATTERN "*.json" PATTERN "*.txt")
