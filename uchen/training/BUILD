cc_library(
    name = "training",
    hdrs = [
        "backprop.h",
        "grad.h",
        "loss.h",
    ],
    srcs = ["grad.cc"],
    visibility = ["//visibility:public"],
    deps = [
        "@com_google_absl//absl/log",
        "//uchen:runtime",
        "//uchen:utils",
    ],
)
