#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "m1engine/metal/pipelines.hpp"

#include <CoreFoundation/CoreFoundation.h>

#include "m1engine/core/log.hpp"

namespace m1engine {

namespace {

// Pipeline states are stored in the cache as opaque void* handles. This
// translation unit owns them with an explicit retain/release pair so the
// registry destructor can release them without ARC types in the header.
void* retain_pipeline(id<MTLComputePipelineState> state) {
    return (void*)CFBridgingRetain(state);
}

void release_pipeline(void* pipeline) {
    (void)CFBridgingRelease(pipeline);
}

void log_ns_error(const char* what, NSError* error) {
    if (error == nil) {
        log(LogLevel::Error, what);
        return;
    }
    const char* detail = error.localizedDescription.UTF8String;
    std::string message = what;
    if (detail != nullptr) {
        message += ": ";
        message += detail;
    }
    log(LogLevel::Error, message);
}

}  // namespace

PipelineRegistry::~PipelineRegistry() {
    for (auto& entry : cache_) {
        release_pipeline(entry.second);
    }
    cache_.clear();
}

Result<std::unique_ptr<PipelineRegistry>> PipelineRegistry::create(void* device,
                                                                  void* library) {
    if (device == nullptr || library == nullptr) {
        return Result<std::unique_ptr<PipelineRegistry>>::error(
            StatusCode::InvalidArgument, "pipeline registry needs device and library");
    }
    std::unique_ptr<PipelineRegistry> registry(new PipelineRegistry());
    registry->device_ = device;
    registry->library_ = library;
    return Result<std::unique_ptr<PipelineRegistry>>::ok(std::move(registry));
}

Result<PipelineHandle> PipelineRegistry::pipeline(const PipelineKey& key) {
    if (key.name.empty()) {
        return Result<PipelineHandle>::error(StatusCode::InvalidArgument,
                                             "pipeline key name is empty");
    }

    const auto cached = cache_.find(key.name);
    if (cached != cache_.end()) {
        return Result<PipelineHandle>::ok(PipelineHandle{cached->second, key.name});
    }

    @autoreleasepool {
        auto* device = (__bridge id<MTLDevice>)device_;
        auto* library = (__bridge id<MTLLibrary>)library_;

        NSString* function_name = [NSString stringWithUTF8String:key.name.c_str()];
        if (function_name == nil) {
            return Result<PipelineHandle>::error(StatusCode::InvalidArgument,
                                                 "pipeline key name is not valid UTF-8");
        }

        id<MTLFunction> function = [library newFunctionWithName:function_name];
        if (function == nil) {
            const std::string message = "unknown kernel function: " + key.name;
            log(LogLevel::Warn, message);
            return Result<PipelineHandle>::error(StatusCode::Unsupported,
                                                 "unknown kernel function name");
        }

        NSError* error = nil;
        id<MTLComputePipelineState> state =
            [device newComputePipelineStateWithFunction:function error:&error];
        if (state == nil || error != nil) {
            log_ns_error("failed to create compute pipeline state", error);
            return Result<PipelineHandle>::error(StatusCode::MetalError,
                                                 "failed to create compute pipeline state");
        }

        void* native = retain_pipeline(state);
        cache_.emplace(key.name, native);
        return Result<PipelineHandle>::ok(PipelineHandle{native, key.name});
    }
}

}  // namespace m1engine
