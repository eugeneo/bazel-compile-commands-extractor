cc_library(
    name = "runtime",
    hdrs = [
        "core.h",
        "layers.h",
        "model.h",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "@com_google_absl//absl/log:check",
    ],
)

cc_library(
    name = "utils",
    hdrs = ["utils.h"],
    srcs = ["utils.cc"],
    visibility = ["//visibility:public"],
    deps = [
        "@com_google_absl//absl/log:check",
    ],
)
