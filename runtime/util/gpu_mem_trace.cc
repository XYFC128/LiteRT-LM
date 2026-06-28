// Copyright 2026 The ODML Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "runtime/util/gpu_mem_trace.h"

#include <atomic>
#include <cstdint>

#if defined(__ANDROID__)
#include <cerrno>
#include <cstring>
#include <linux/bpf.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace litert::lm {
namespace {

// Process-global breakdown, written once by the executor at engine init and
// read by the C API thereafter. The model is loaded on one thread before any
// reader exists, but relaxed atomics keep the read/write well-defined.
std::atomic<int64_t> g_weights_bytes{-1};
std::atomic<int64_t> g_kv_cache_bytes{-1};
std::atomic<int64_t> g_resident_total_bytes{-1};
std::atomic<bool> g_recorded{false};

} // namespace

void SetModelWeightsBytes(int64_t bytes) {
  g_weights_bytes.store(bytes, std::memory_order_relaxed);
  g_recorded.store(true, std::memory_order_relaxed);
}

void SetModelKvCacheBytes(int64_t bytes) {
  g_kv_cache_bytes.store(bytes, std::memory_order_relaxed);
  g_recorded.store(true, std::memory_order_relaxed);
}

void SetModelResidentTotalBytes(int64_t bytes) {
  g_resident_total_bytes.store(bytes, std::memory_order_relaxed);
  g_recorded.store(true, std::memory_order_relaxed);
}

bool GetModelMemBreakdown(int64_t *weights, int64_t *kv_cache,
                          int64_t *resident_total) {
  if (!g_recorded.load(std::memory_order_relaxed)) {
    return false;
  }
  if (weights) {
    *weights = g_weights_bytes.load(std::memory_order_relaxed);
  }
  if (kv_cache) {
    *kv_cache = g_kv_cache_bytes.load(std::memory_order_relaxed);
  }
  if (resident_total) {
    *resident_total = g_resident_total_bytes.load(std::memory_order_relaxed);
  }
  return true;
}

int64_t ReadProcessGpuMemTotalBytes() {
#if defined(__ANDROID__)
  // The kernel's gpu_mem/gpu_mem_total tracepoint is backed by a pinned BPF
  // hash map: key = (gpu_id << 32) | pid (u64), value = bytes (u64). Look up
  // our own pid on gpu_id 0 (so the key is just the pid). Any failure -> -1 so
  // the caller falls back to a logical estimate.
  static const char kPinPath[] = "/sys/fs/bpf/map_gpuMem_gpu_mem_total_map";

  union bpf_attr get_attr;
  std::memset(&get_attr, 0, sizeof(get_attr));
  get_attr.pathname = reinterpret_cast<uint64_t>(kPinPath);
  long map_fd = syscall(__NR_bpf, BPF_OBJ_GET, &get_attr, sizeof(get_attr));
  if (map_fd < 0) {
    return -1;
  }

  uint64_t key = static_cast<uint64_t>(getpid()); // gpu_id 0 -> upper bits zero
  uint64_t value = 0;
  union bpf_attr lookup_attr;
  std::memset(&lookup_attr, 0, sizeof(lookup_attr));
  lookup_attr.map_fd = static_cast<uint32_t>(map_fd);
  lookup_attr.key = reinterpret_cast<uint64_t>(&key);
  lookup_attr.value = reinterpret_cast<uint64_t>(&value);
  long rc =
      syscall(__NR_bpf, BPF_MAP_LOOKUP_ELEM, &lookup_attr, sizeof(lookup_attr));
  int lookup_errno = errno;
  close(static_cast<int>(map_fd));
  if (rc < 0) {
    // The map is reachable (BPF_OBJ_GET succeeded); a missing key just means
    // the process has not allocated any GPU memory yet -> 0 bytes resident.
    // Only a genuine error (e.g. EPERM) is reported as unavailable.
    return lookup_errno == ENOENT ? 0 : -1;
  }
  return static_cast<int64_t>(value);
#else
  return -1;
#endif
}

} // namespace litert::lm
