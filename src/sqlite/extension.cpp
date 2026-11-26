// Extension entry point. SQLite derives the symbol name from the file name:
// loading "veclite.dll" / "veclite.so" calls sqlite3_veclite_init.
#include "sqlite3ext.h"
SQLITE_EXTENSION_INIT1

#include "vtab.hpp"

#if defined(_WIN32) && !defined(VECLITE_STATIC)
#define VECLITE_EXPORT __declspec(dllexport)
#elif defined(__GNUC__) && !defined(VECLITE_STATIC)
#define VECLITE_EXPORT __attribute__((visibility("default")))
#else
#define VECLITE_EXPORT
#endif

extern "C" VECLITE_EXPORT int sqlite3_veclite_init(sqlite3* db, char** pzErrMsg,
                                                   const sqlite3_api_routines* pApi) {
  SQLITE_EXTENSION_INIT2(pApi);
  int rc = veclite::sql::register_module(db);
  if (rc == SQLITE_OK) rc = veclite::sql::register_functions(db);
  if (rc != SQLITE_OK && pzErrMsg) *pzErrMsg = sqlite3_mprintf("veclite: initialization failed (%d)", rc);
  return rc;
}
