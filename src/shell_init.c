/* Registers VecLite with every connection opened by the bundled sqlite3
** shell (built with -DSQLITE_SHELL_INIT_PROC=veclite_shell_init). */
#include "sqlite3.h"

int sqlite3_veclite_init(sqlite3* db, char** pzErrMsg, const void* pApi);

void veclite_shell_init(void) {
  sqlite3_initialize();
  sqlite3_auto_extension((void (*)(void))sqlite3_veclite_init);
}
