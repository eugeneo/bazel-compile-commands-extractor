cc_library(
    name = "runtime",
    hdrs = [
        "model.h",
        "v2.h",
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
    ],
)
