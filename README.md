# m1engine

Bare-metal C++20 / Objective-C++ / Metal inference engine targeting
Qwen4-35B-A3B on an 8 GB M1 MacBook Air.

This repository is currently a buildable scaffold. Design notes and baseline
measurements are kept locally in `.docs/` and are intentionally untracked
during implementation.

## Layout

```
include/m1engine/
├── engine_types.hpp   constants, expert records, KV and I/O structs
└── metal_probe.hpp    small Metal device probe

src/
├── main.cpp           entry point
└── metal_probe.mm     Objective-C++ / Metal implementation
```

## Requirements

- macOS 13 or newer on Apple silicon
- Xcode Command Line Tools
- CMake 3.24+

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/m1engine
```

On this 8 GB M1 Air, the default generator is Unix Makefiles. If Ninja is
installed, add `-G Ninja`.

## Test

```sh
ctest --test-dir build --output-on-failure
```

The smoke test runs the binary and checks that a Metal device is available.
