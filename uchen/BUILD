cc_library(
    name = "runtime",
    hdrs = [
        "core.h",
        "layers.h",
        "model.h",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":utils",
        "@abseil-cpp//absl/log:check",
    ],
)

cc_library(
    name = "utils",
    srcs = ["utils.cc"],
    hdrs = ["utils.h"],
    visibility = ["//visibility:public"],
    deps = [
        "@abseil-cpp//absl/log:check",
    ],
)
