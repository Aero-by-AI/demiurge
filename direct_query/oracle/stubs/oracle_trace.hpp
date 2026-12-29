#pragma once
// Target of the "// DUMP" lines make_oracle.py adds to reference.cpp.
#include <cstdint>
#include <span>
#include <vector>

#include "oracle_api.h"

extern OracleTrace* g_oracle_trace;   // Null: no dump.
extern bool g_oracle_any_geometry;    // True: tiny shapes pass Validated().

inline void OracleDump(const char* name, int layer, std::span<const float> v) {
  if (g_oracle_trace == nullptr)
    return;
  g_oracle_trace->marks.push_back(
      {name, layer, g_oracle_trace->values.size(), v.size()});
  g_oracle_trace->values.insert(g_oracle_trace->values.end(), v.begin(),
                                v.end());
}
inline void OracleDumpIds(const char* name, int layer,
                          std::span<const std::uint32_t> v) {
  std::vector<float> ids;
  for (const std::uint32_t id : v)
    ids.push_back(static_cast<float>(id));
  OracleDump(name, layer, ids);
}
