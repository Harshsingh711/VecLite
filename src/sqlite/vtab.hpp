#pragma once

#include "sqlite_api.hpp"

namespace veclite::sql {

// Registers the `veclite` virtual table module on db.
int register_module(sqlite3* db);
// Registers scalar SQL functions (veclite_distance, veclite_version, ...).
int register_functions(sqlite3* db);
const char* version();

}  // namespace veclite::sql
