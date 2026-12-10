#if !defined(__OBJC__)
#error "m1engine metal headers require Objective-C++ (.mm)"
#endif

#pragma once

#include <memory>
#include <string>
#include <unordered_map>

#include "m1engine/core/status.hpp"

namespace m1engine {

// Identifies a kernel by its function name inside the engine's Metal
// library. The name is stable across runs and is the cache key.
struct PipelineKey {
    std::string name;

    bool operator==(const PipelineKey&) const = default;
};

// A compute pipeline state owned by a PipelineRegistry.
//
// `native` is an opaque handle to the underlying MTLComputePipelineState.
// The registry retains the object, so a handle stays valid as long as the
// owning MetalContext (and its registry) is alive. Copying a handle does
// not transfer ownership.
struct PipelineHandle {
    void* native = nullptr;
    std::string name;

    explicit operator bool() const noexcept { return native != nullptr; }
};

// One command buffer borrowed from the context's command queue.
//
// Lifecycle (single-use):
//   begin()     -> fresh batch: native set, submitted == false
//   submit()    -> commits the buffer, submitted == true; batch stays
//                  usable for wait(), but cannot be submitted again
//   wait()      -> waits for completion, then consumes the batch:
//                  native == nullptr, submitted == false
// Calling submit()/wait() in any other state is an InvalidArgument error.
// The caller owns the batch until wait(): dropping a begun batch without
// wait() leaks its command buffer reference.
struct CommandBatch {
    void* native = nullptr;  // MTLCommandBuffer*
    bool submitted = false;

    explicit operator bool() const noexcept { return native != nullptr; }
};

// Cache of pipeline states for one (device, library) pair.
//
// The registry owns every pipeline state it creates: states are retained
// explicitly in the implementation and released when the registry is
// destroyed. `device` and `library` are borrowed opaque handles
// (MTLDevice* / MTLLibrary*); their owner must outlive the registry.
// Not thread-safe: the engine uses it from a single thread.
class PipelineRegistry {
public:
    // `device` / `library` are opaque non-null handles owned elsewhere.
    [[nodiscard]] static Result<std::unique_ptr<PipelineRegistry>> create(
        void* device, void* library);

    // Creates (or returns the cached) pipeline state for `key`.
    // Same key always yields the same native handle.
    // Empty name -> InvalidArgument; unknown function name ->
    // Unsupported; pipeline-state creation failure -> MetalError.
    [[nodiscard]] Result<PipelineHandle> pipeline(const PipelineKey& key);

    ~PipelineRegistry();

    PipelineRegistry(const PipelineRegistry&) = delete;
    PipelineRegistry& operator=(const PipelineRegistry&) = delete;

private:
    PipelineRegistry() = default;

    void* device_ = nullptr;                // borrowed MTLDevice*
    void* library_ = nullptr;               // borrowed MTLLibrary*
    std::unordered_map<std::string, void*> cache_;  // name -> retained MTLComputePipelineState*
};

}  // namespace m1engine
