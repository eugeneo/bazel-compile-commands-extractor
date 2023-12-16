cc_library(
    name = "runtime",
    hdrs = [
        "core.h",
        "linear.h",
        "model.h",
        "sigmoidsoftmax.h",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "@com_google_absl//absl/log:check",
    ],
)

cc_library(
    name = "learning",
    hdrs = [
        "backprop.h",
        "grad.h",
        "loss.h",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":runtime",
        ":utils",
    ],
)

cc_library(
    name = "utils",
    hdrs = ["utils.h"],
    visibility = ["//visibility:public"],
)
