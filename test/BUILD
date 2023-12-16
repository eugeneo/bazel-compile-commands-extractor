cc_test(
    name = "linear_test",
    srcs = ["linear.test.cc"],
    deps = [
        "//uchen:runtime",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "model_test",
    srcs = ["model.test.cc"],
    deps = [
        "//uchen:runtime",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "softmax_test",
    srcs = ["softmax.test.cc"],
    deps = [
        "//uchen:runtime",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "test_lib",
    testonly = True,
    srcs = [],
    hdrs = ["test_lib.h"],
    visibility = ["//visibility:public"],
    deps = [
        "@com_google_googletest//:gtest",
    ],
)
