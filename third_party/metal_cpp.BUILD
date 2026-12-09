# Copyright 2026 The jax-graft Authors
# SPDX-License-Identifier: Apache-2.0

# Apple's metal-cpp: header-only C++ bindings for Metal/Foundation/QuartzCore.
load("@rules_cc//cc:defs.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "metal_cpp",
    hdrs = glob(["**/*.hpp"]),
    includes = ["."],
)
