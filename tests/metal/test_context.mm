// End-to-end checks for the Metal context: device, queue, library,
// pipeline cache, batch lifecycle, and a real kernel dispatch.
// Objective-C++ because the public Metal headers require it.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstdio>
#include <vector>

#include "m1engine/metal/context.hpp"

namespace {

int failures = 0;

void check(bool condition, const char* expression, int line) {
    if (!condition) {
        std::printf("FAIL (line %d): %s\n", line, expression);
        ++failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __LINE__)

// Verifies the noop kernel really ran through the GPU: pipeline from
// the cache, encoded on a batch, submitted, awaited, contents intact.
bool dispatch_noop(m1engine::MetalContext& context) {
    @autoreleasepool {
        auto pipeline = context.pipeline({"m1engine_common_noop"});
        if (!pipeline) {
            return false;
        }
        auto batch = context.begin();
        if (!batch) {
            return false;
        }

        constexpr std::uint32_t count = 64;
        std::vector<float> values(count, 1.5f);
        auto* device = (__bridge id<MTLDevice>)context.device_native();
        id<MTLBuffer> buffer = [device newBufferWithBytes:values.data()
                                                   length:count * sizeof(float)
                                                  options:MTLResourceStorageModeShared];
        if (buffer == nil) {
            return false;
        }

        id<MTLCommandBuffer> command = (__bridge id<MTLCommandBuffer>)batch->native;
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (encoder == nil) {
            return false;
        }
        [encoder setComputePipelineState:(__bridge id<MTLComputePipelineState>)pipeline->native];
        [encoder setBuffer:buffer offset:0 atIndex:0];
        std::uint32_t n = count;
        [encoder setBytes:&n length:sizeof(n) atIndex:1];
        [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(count, 1, 1)];
        [encoder endEncoding];
        encoder = nil;

        if (!context.submit(*batch)) {
            return false;
        }
        if (!context.wait(*batch)) {
            return false;
        }

        const float* contents = static_cast<const float*>(buffer.contents);
        for (std::uint32_t i = 0; i < count; ++i) {
            if (std::fabs(contents[i] - 1.5f) > 0.0f) {
                return false;
            }
        }
        return true;
    }
}

}  // namespace

int main() {
    using namespace m1engine;

    auto created = MetalContext::create();
    CHECK(created.has_value());
    if (!created) {
        std::printf("device: <unavailable>\n");
        return 1;
    }
    auto context = std::move(*created);
    std::printf("device: %s\n", context->device_name().c_str());
    CHECK(!context->device_name().empty());
    CHECK(context->device_native() != nullptr);

    // Pipeline creation and cache stability.
    auto first = context->pipeline({"m1engine_common_noop"});
    CHECK(first.has_value());
    CHECK(first && first->native != nullptr);
    auto second = context->pipeline({"m1engine_common_noop"});
    CHECK(second.has_value());
    CHECK(first && second && first->native == second->native);

    // Unknown function: error, no crash, context still usable.
    auto unknown = context->pipeline({"definitely_not_a_kernel_xyz"});
    CHECK(!unknown.has_value());
    CHECK(unknown.status().code == StatusCode::Unsupported);
    auto after_unknown = context->pipeline({"m1engine_common_noop"});
    CHECK(after_unknown.has_value());

    // Empty name.
    auto empty = context->pipeline({""});
    CHECK(!empty.has_value());
    CHECK(empty.status().code == StatusCode::InvalidArgument);

    // Batch lifecycle: begin -> wait(early) -> submit -> submit ->
    // wait -> wait(consumed).
    auto batch = context->begin();
    CHECK(batch.has_value());
    if (batch) {
        CHECK(context->wait(*batch).code == StatusCode::InvalidArgument);
        CHECK(context->submit(*batch).is_ok());
        CHECK(context->submit(*batch).code == StatusCode::InvalidArgument);
        CHECK(context->wait(*batch).is_ok());
        CHECK(context->wait(*batch).code == StatusCode::InvalidArgument);
        CHECK(!static_cast<bool>(*batch));
    }

    // Real dispatch of the noop kernel.
    CHECK(dispatch_noop(*context));

    // Sequential contexts: create/destroy/create without a crash.
    context.reset();
    auto recreated = MetalContext::create();
    CHECK(recreated.has_value());
    if (recreated) {
        CHECK(dispatch_noop(**recreated));
    }

    if (failures == 0) {
        std::printf("all checks passed\n");
        return 0;
    }
    std::printf("%d check(s) failed\n", failures);
    return 1;
}
