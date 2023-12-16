cc_test(
    name = "grad_e2e_test",
    srcs = ["grad.e2e.test.cc"],
    deps = [
        "//uchen:learning",
        "//uchen:runtime",
        "//uchen:utils",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "grad_test",
    srcs = ["grad.test.cc"],
    deps = [
        ":test_lib",
        "//uchen:learning",
        "//uchen:runtime",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "gradient_builder_test",
    srcs = ["gradient_builder.test.cc"],
    deps = [
        ":test_lib",
        "//uchen:learning",
        "//uchen:runtime",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "linear_test",
    srcs = ["linear.test.cc"],
    deps = [
        "//uchen:learning",
        "//uchen:runtime",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "loss_test",
    srcs = ["loss.test.cc"],
    deps = [
        ":test_lib",
        "//uchen:learning",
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
    name = "sigmoidsoftmax_test",
    srcs = ["sigmoidsoftmax.test.cc"],
    deps = [
        "//uchen:runtime",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "test_lib",
    srcs = [],
    hdrs = ["test_lib.h"],
    deps = [
        "@com_google_googletest//:gtest",
    ],
)
