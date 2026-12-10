#if !defined(__OBJC__)
#error "m1engine metal headers require Objective-C++ (.mm)"
#endif

#pragma once

#include <memory>
#include <string>

#include "m1engine/core/status.hpp"
#include "m1engine/metal/pipelines.hpp"

namespace m1engine {

// Owns the engine's single Metal device, command queue, shader library,
// and pipeline registry. There is exactly one device for the whole
// engine: later subsystems borrow it through device_native() instead of
// creating their own.
//
// Metal failures are reported as Status/Result values, never exceptions.
// Error-code mapping used here:
//   empty pipeline name, null/invalid batch, wrong batch state
//       -> InvalidArgument
//   kernel function name not present in the library -> Unsupported
//   missing device/queue/library, pipeline creation or command-buffer
//   execution failures -> MetalError (detail is logged, not returned,
//   because Status messages are non-owning string views)
class MetalContext {
public:
    // Creates the one device, a command queue, and loads the engine
    // library. Library search order:
    //   1. $M1ENGINE_METALLIB (if set, it must load)
    //   2. m1engine.metallib next to the running executable
    //   3. ./m1engine.metallib in the current working directory
    //   4. the device's default library
    [[nodiscard]] static Result<std::unique_ptr<MetalContext>> create();

    // Cached pipeline lookup; see PipelineRegistry::pipeline().
    [[nodiscard]] Result<PipelineHandle> pipeline(const PipelineKey& key);

    // Starts a fresh command buffer from the queue.
    [[nodiscard]] Result<CommandBatch> begin();

    // Commits the batch (async). The batch is single-use: submitting
    // twice, or submitting an invalid/consumed batch, is InvalidArgument.
    // After a successful submit the batch remains valid for wait().
    [[nodiscard]] Status submit(CommandBatch& batch);

    // Waits for a submitted batch to finish GPU work and consumes it.
    // Waiting before submit, or on an invalid/consumed batch, is
    // InvalidArgument. A failed command buffer reports MetalError.
    [[nodiscard]] Status wait(CommandBatch& batch);

    // The one MTLDevice* as an opaque handle, borrowed by the caller.
    void* device_native();
    const void* device_native() const;

    [[nodiscard]] std::string device_name() const;

    ~MetalContext();

    MetalContext(const MetalContext&) = delete;
    MetalContext& operator=(const MetalContext&) = delete;

private:
    MetalContext();

    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string device_name_;
};

}  // namespace m1engine
