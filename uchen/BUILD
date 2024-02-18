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
        "@com_google_absl//absl/log:check",
    ],
)

cc_library(
    name = "utils",
    srcs = ["utils.cc"],
    hdrs = ["utils.h"],
    visibility = ["//visibility:public"],
    deps = [
        "@com_google_absl//absl/log:check",
    ],
)
