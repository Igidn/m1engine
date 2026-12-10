#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach-o/dyld.h>

#include "m1engine/metal/context.hpp"

#include <cstdlib>

#include "m1engine/core/log.hpp"

namespace m1engine {

namespace {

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

bool file_exists(const std::string& path) {
    return [[NSFileManager defaultManager]
        fileExistsAtPath:[NSString stringWithUTF8String:path.c_str()]];
}

// Directory containing the running executable (CLI tools have no app
// bundle to look inside). Empty string when it cannot be determined.
std::string executable_directory() {
    char buffer[4096];
    uint32_t size = sizeof(buffer);
    if (_NSGetExecutablePath(buffer, &size) != 0) {
        return {};
    }
    std::string path(buffer);
    const std::string::size_type slash = path.find_last_of('/');
    if (slash == std::string::npos) {
        return {};
    }
    return path.substr(0, slash);
}

// Loads the engine metallib. Search order (see context.hpp): environment
// override, sibling of the executable, current directory, then the
// device's default library. Returns nullptr when nothing loads; every
// candidate path actually tried is logged so failures stay diagnosable.
id<MTLLibrary> load_engine_library(id<MTLDevice> device) {
    const char* override_path = std::getenv("M1ENGINE_METALLIB");
    if (override_path != nullptr && override_path[0] != '\0') {
        NSString* path = [NSString stringWithUTF8String:override_path];
        NSError* error = nil;
        id<MTLLibrary> library =
            [device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
        if (library == nil) {
            log_ns_error("failed to load Metal library from M1ENGINE_METALLIB",
                         error);
            log(LogLevel::Error, std::string("metallib path: ") + override_path);
        }
        return library;
    }

    std::string searched;
    const std::string directory = executable_directory();
    if (!directory.empty()) {
        const std::string sibling = directory + "/m1engine.metallib";
        searched += sibling;
        if (file_exists(sibling)) {
            NSString* path = [NSString stringWithUTF8String:sibling.c_str()];
            NSError* error = nil;
            id<MTLLibrary> library =
                [device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
            if (library != nil) {
                return library;
            }
            log_ns_error("failed to load Metal library next to executable", error);
        }
    }

    searched += "; ./m1engine.metallib";
    if (file_exists("m1engine.metallib")) {
        NSString* path = [NSString stringWithUTF8String:"m1engine.metallib"];
        NSError* error = nil;
        id<MTLLibrary> library =
            [device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
        if (library != nil) {
            return library;
        }
        log_ns_error("failed to load Metal library from current directory", error);
    }

    id<MTLLibrary> fallback = [device newDefaultLibrary];
    if (fallback == nil) {
        log(LogLevel::Error, "no Metal library found; searched: " + searched);
    }
    return fallback;
}

}  // namespace

// Device, queue, and library are held as strong ARC references inside
// this implementation-only type; the public header stays free of
// Objective-C types. The pipeline registry borrows device and library,
// so it is destroyed first (see ~MetalContext).
struct MetalContext::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    std::unique_ptr<PipelineRegistry> registry;
};

MetalContext::MetalContext() = default;

MetalContext::~MetalContext() {
    if (impl_ == nullptr) {
        return;
    }
    // Release in dependency order: cached pipelines first (registry),
    // then the library and queue that rely on the device, then the
    // device itself. Nil-ing a strong ARC field releases the object.
    impl_->registry.reset();
    impl_->library = nil;
    impl_->queue = nil;
    impl_->device = nil;
    impl_.reset();
}

Result<std::unique_ptr<MetalContext>> MetalContext::create() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            log(LogLevel::Error, "no Metal device available");
            return Result<std::unique_ptr<MetalContext>>::error(
                StatusCode::MetalError, "no Metal device available");
        }

        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil) {
            log(LogLevel::Error, "failed to create Metal command queue");
            return Result<std::unique_ptr<MetalContext>>::error(
                StatusCode::MetalError, "failed to create Metal command queue");
        }

        id<MTLLibrary> library = load_engine_library(device);
        if (library == nil) {
            return Result<std::unique_ptr<MetalContext>>::error(
                StatusCode::MetalError, "failed to load Metal library");
        }

        auto registry = PipelineRegistry::create((__bridge void*)device,
                                                 (__bridge void*)library);
        if (!registry) {
            return Result<std::unique_ptr<MetalContext>>::error(registry.status());
        }

        std::unique_ptr<MetalContext> context(new MetalContext());
        context->impl_ = std::make_unique<Impl>();
        context->impl_->device = device;
        context->impl_->queue = queue;
        context->impl_->library = library;
        context->impl_->registry = std::move(*registry);

        const char* name = device.name.UTF8String;
        context->device_name_ = name != nullptr ? name : "unknown";
        return Result<std::unique_ptr<MetalContext>>::ok(std::move(context));
    }
}

Result<PipelineHandle> MetalContext::pipeline(const PipelineKey& key) {
    @autoreleasepool {
        return impl_->registry->pipeline(key);
    }
}

Result<CommandBatch> MetalContext::begin() {
    @autoreleasepool {
        id<MTLCommandBuffer> buffer = [impl_->queue commandBuffer];
        if (buffer == nil) {
            log(LogLevel::Error, "failed to create Metal command buffer");
            return Result<CommandBatch>::error(StatusCode::MetalError,
                                               "failed to create Metal command buffer");
        }
        // The command buffer is retained by the queue's in-flight list
        // until it completes; CFRetain keeps our handle valid until
        // wait() releases it after consumption.
        void* native = (void*)CFBridgingRetain(buffer);
        return Result<CommandBatch>::ok(CommandBatch{native, false});
    }
}

Status MetalContext::submit(CommandBatch& batch) {
    if (batch.native == nullptr) {
        return Status::error(StatusCode::InvalidArgument,
                             "submit of invalid or consumed command batch");
    }
    if (batch.submitted) {
        return Status::error(StatusCode::InvalidArgument,
                             "command batch already submitted");
    }
    @autoreleasepool {
        auto* buffer = (__bridge id<MTLCommandBuffer>)batch.native;
        [buffer commit];
        batch.submitted = true;
        return Status::ok();
    }
}

Status MetalContext::wait(CommandBatch& batch) {
    if (batch.native == nullptr) {
        return Status::error(StatusCode::InvalidArgument,
                             "wait on invalid or consumed command batch");
    }
    if (!batch.submitted) {
        return Status::error(StatusCode::InvalidArgument,
                             "wait before submit");
    }
    @autoreleasepool {
        auto* buffer = (__bridge id<MTLCommandBuffer>)batch.native;
        [buffer waitUntilCompleted];

        Status result = Status::ok();
        if (buffer.error != nil) {
            log_ns_error("Metal command buffer failed", buffer.error);
            result = Status::error(StatusCode::MetalError,
                                   "Metal command buffer failed");
        }

        // Single-use: the batch is consumed whether wait succeeded or
        // the GPU reported an error.
        (void)CFBridgingRelease(batch.native);
        batch.native = nullptr;
        batch.submitted = false;
        return result;
    }
}

void* MetalContext::device_native() {
    return (__bridge void*)impl_->device;
}

const void* MetalContext::device_native() const {
    return (__bridge const void*)impl_->device;
}

std::string MetalContext::device_name() const {
    return device_name_;
}

}  // namespace m1engine
