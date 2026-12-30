#!/bin/sh
# Compiles gufo 0.42 as an engine that runs inside the Demiurge. No card is needed to compile.
#
#   build_plugin.sh GUFO_SOURCE CONFIGURE...
#
# GUFO_SOURCE: a copy of the gufo 0.42 source, in the environment where gufo itself compiles with ROCm. Three things are added to it: the folder
# demiurge/, one target in src/models/qwen4_35b_a3b/extension.cmake, and the build folder build-demiurge/. No source of gufo is changed.
# CONFIGURE: the options you give to cmake for gufo (for instance -C profile.cmake). CORES=8 is the default.
# At the end: GUFO_SOURCE/build-demiurge/.../libdemiurge_gufo.so
set -e
[ -f "$1/src/models/qwen4_35b_a3b/extension.cmake" ] || { echo "usage: build_plugin.sh GUFO_SOURCE CONFIGURE..."; exit 1; }
HERE=$(cd "$(dirname "$0")/../direct_query" && pwd); cd "$1"; shift
mkdir -p demiurge; cp "$HERE"/src/Plugin.h "$HERE"/src/PluginHost.h "$HERE"/src/PluginState.h "$HERE"/src/PluginAgents.h "$HERE"/src/PluginMemory.h "$HERE"/plugins/plugin_gufo*.cpp demiurge/
grep -q demiurge_gufo src/models/qwen4_35b_a3b/extension.cmake || cat >>src/models/qwen4_35b_a3b/extension.cmake <<'IN'

if(TARGET gufo_qwen4_35b_a3b_hip)
  add_library(demiurge_gufo SHARED EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/demiurge/plugin_gufo_memory.cpp)
  target_compile_features(demiurge_gufo PRIVATE cxx_std_20)
  target_include_directories(demiurge_gufo PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/demiurge)
  target_link_libraries(demiurge_gufo PRIVATE gufo_qwen4_35b_a3b_hip gufo_qwen4_35b_a3b gufo_qwen_qwen4exp_engine gufo_core)
  target_link_options(demiurge_gufo PRIVATE LINKER:--no-undefined LINKER:--exclude-libs,ALL)
endif()
IN
cmake -S . -B build-demiurge -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON "-DGUFO_EXTENSIONS=qwen;qwen4_35b_a3b" "$@"
cmake --build build-demiurge --target demiurge_gufo --parallel "${CORES:-8}"
find build-demiurge -name libdemiurge_gufo.so
