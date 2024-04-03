cc_library(
    name = "training",
    srcs = ["grad.cc"],
    hdrs = [
        "backprop.h",
        "grad.h",
        "loss.h",
        "model_gradients.h",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "//uchen:runtime",
        "//uchen:utils",
        "//uchen/input:text",
        "@com_google_absl//absl/log",
    ],
)

cc_library(
    name = "rnn",
    srcs = [],
    hdrs = ["rnn.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":training",
        "//uchen:runtime",
    ],
)
