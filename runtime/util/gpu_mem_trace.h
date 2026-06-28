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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_UTIL_GPU_MEM_TRACE_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_UTIL_GPU_MEM_TRACE_H_

#include <cstdint>

namespace litert::lm {

// One-shot GPU-memory breakdown for the loaded model, in bytes. The executor
// computes these once during construction (engine init); the C API surfaces
// them afterwards (see litert_lm_engine_get_mem_breakdown) so a host harness
// can report them without a Perfetto trace. The allocation is static, so the
// values are final the moment the executor finishes building.
//
// The categories break down the otherwise-opaque kernel gpu_mem_total:
// resident_total is the real GPU residency the model added (measured via
// ReadProcessGpuMemTotalBytes), weights and kv_cache are two semantic pieces of
// it, and the remainder (resident_total - weights - kv_cache) is the graph
// working/scratch footprint. A field is < 0 when it could not be measured (e.g.
// resident_total when the BPF map is unavailable).
//
// Each setter records one category; values default to -1 ("not recorded").
void SetModelWeightsBytes(int64_t bytes);
void SetModelKvCacheBytes(int64_t bytes);
void SetModelResidentTotalBytes(int64_t bytes);

// Reads the breakdown recorded by the setters above. Out-params may be null.
// Returns false if no executor has recorded a breakdown yet (e.g. engine init
// has not run), leaving the out-params untouched.
bool GetModelMemBreakdown(int64_t *weights, int64_t *kv_cache,
                          int64_t *resident_total);

// Returns this process's current GPU-resident memory in bytes, read from the
// kernel `gpu_mem/gpu_mem_total` tracepoint's backing BPF map (the same source
// Perfetto's gpu_mem_total counter reads). Bracketing an allocation phase with
// two of these reads yields the real GPU footprint that phase added — used to
// measure resident model-weight bytes after the GPU relays out / converts them,
// which the logical on-disk size does not capture.
//
// Returns -1 if the map is unavailable (off-Android, non-root, or blocked by
// SELinux), so callers can fall back to a logical estimate.
int64_t ReadProcessGpuMemTotalBytes();

} // namespace litert::lm

#endif // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_UTIL_GPU_MEM_TRACE_H_
