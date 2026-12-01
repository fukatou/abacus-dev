addtest(
  TARGET MODULE_RPA_rpa_lri_detail_test
  LIBS parameter base device
  SOURCES test_rpa_lri_detail.cpp ../rpa_lri_detail.cpp ../rpa_lri_coeff_v1.cpp
          ../rpa_lri_bz_io.cpp ../module_librpa_io/librpa_bz_sampling.cpp
          ../../../source_base/test/mpi_test_main.cpp)
if(MPIEXEC_EXECUTABLE)
  add_test(
    NAME MODULE_RPA_overlap_reduce_mpi4
    COMMAND
      ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
      $<TARGET_FILE:MODULE_RPA_rpa_lri_detail_test> ${MPIEXEC_POSTFLAGS}
      --gtest_filter=RpaLriDetail.SumsOverlapBlockOnEveryRank)
  set_tests_properties(MODULE_RPA_overlap_reduce_mpi4
                       PROPERTIES PROCESSORS 4 ENVIRONMENT "OMP_NUM_THREADS=1")
endif()
addtest(
  TARGET MODULE_RPA_rpa_lri_band_io_test
  LIBS parameter base device
  SOURCES test_rpa_lri_band_io.cpp ../rpa_lri_band_io.cpp)
