cc_library(
    name = "tensor",
    hdrs = [
        "index.h",
        "iterator.h",
        "multiplication.h",
        "operations.h",
        "tensor.h",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/strings",
    ],
)

cc_library(
    name = "uchen",
    hdrs = [
        "grad.h",
        "layer.h",
        "linear.h",
        "loss.h",
        "model.h",
        "nonlinear.h",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":tensor",
    ],
)

cc_library(
    name = "extras",
    hdrs = [
        "extras.h",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":tensor",
        "@com_google_absl//absl/functional:any_invocable",
    ],
)
