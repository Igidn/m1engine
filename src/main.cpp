#include <cstdio>
#include <string>

#include "m1engine/metal_probe.hpp"

int main() {
    std::printf("m1engine %s\n", m1engine::version().c_str());

    const std::string device = m1engine::metal_device_name();
    std::printf("Metal device: %s\n", device.c_str());

    return device == "none" ? 1 : 0;
}
