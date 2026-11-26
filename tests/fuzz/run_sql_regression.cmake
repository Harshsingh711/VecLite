# Runs one SQL regression script through the VecLite shell; fails on crash
# or non-zero exit. Usage: cmake -DSHELL=<sqlite3-veclite> -DSCRIPT=<file.sql> -P run_sql_regression.cmake
execute_process(
  COMMAND ${SHELL} :memory:
  INPUT_FILE ${SCRIPT}
  RESULT_VARIABLE rc
  OUTPUT_VARIABLE out
  ERROR_VARIABLE err)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "regression ${SCRIPT} failed (exit ${rc})\n${out}\n${err}")
endif()
