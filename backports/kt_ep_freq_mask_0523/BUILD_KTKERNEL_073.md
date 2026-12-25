# Build kt-kernel 0.7.3 for .34 (aarch64, Phytium, NATIVE) — recipe (2026-12-25)

Result: kt_kernel-0.7.3-cp312-cp312-linux_aarch64.whl installed on .34 kt-fn.
Measured: single-stream decode 13.2-13.7 -> 16.1-16.4 tps (+18%) under load;
decode batch throughput 28.7-29.7 -> 30.9-32.5 tok/s (2 concurrency).
Backup of 0.7.2: /home/ft/kt34/kt072_backup/kt_kernel_072_env.tar.gz

## Steps
1. source: ktransformers_zw @ v0.7.3 (+ third_party/llama.cpp @ a94e6ff,
   llamafile, pybind11 @ bb05e08). Submodule llama.cpp via `git clone --shared`
   from the user's up-to-date llama.cpp checkout, checkout pinned commit.
2. Env gaps on .34 (no libnuma-dev, no hwloc-dev headers):
   - copied numa.h/numaif.h + hwloc.h + hwloc/ from .31 (/usr/include)
     into /home/ft/kt34/numa_dev/include
   - libnuma.so -> system libnuma.so.1 ; libhwloc.so -> env lib/libsw libhwloc.so.15
     in /home/ft/kt34/numa_dev/lib
   - hwloc.pc (2.7.0) in /home/ft/kt34/numa_dev/lib/pkgconfig
   - crafted hwloc/autogen/config.h (HWLOC_DECLSPEC, __hwloc_attribute_*,
     #define hwloc_uint64_t/pthread/pid types)
3. Local CMakeLists.txt patches (throwaway build tree):
   - find_library(NUMA_LIBRARY NAMES numa HINTS /home/ft/kt34/numa_dev/lib)
4. Build cmd (kt-fn env):
   export CPUINFER_PARALLEL=16 CPUINFER_BUILD_TYPE=Release CPUINFER_LLAMA_BUILD_COPY=ON \
          CPLUS_INCLUDE_PATH=/home/ft/kt34/numa_dev/include \
          LIBRARY_PATH=/home/ft/kt34/numa_dev/lib \
          PKG_CONFIG_PATH=/home/ft/kt34/numa_dev/lib/pkgconfig \
          CFLAGS=-I/home/ft/kt34/numa_dev/include CXXFLAGS=-I/home/ft/kt34/numa_dev/include
   nice -n 15 python -m pip wheel . -w /tmp/ktwhl --no-deps --no-build-isolation
5. Install: python -m pip install --no-deps /tmp/ktwhl/kt_kernel-0.7.3-*.whl
   (running service unaffected; takes effect on next restart)
