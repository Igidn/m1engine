#include "m1engine/metal_probe.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

namespace m1engine {

std::string version() {
    return "0.1.0";
}

std::string metal_device_name() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            return "none";
        }

        const char* name = device.name.UTF8String;
        return name != nullptr ? std::string(name) : std::string("unknown");
    }
}

}  // namespace m1engine
