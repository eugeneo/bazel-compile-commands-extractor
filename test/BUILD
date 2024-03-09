cc_test(
    name = "core_test",
    srcs = ["core.test.cc"],
    deps = [
        ":test_lib",
        "//uchen:runtime",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "layers_test",
    srcs = ["layers.test.cc"],
    deps = [
        ":test_lib",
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
        ":test_lib",
        "//uchen:runtime",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "rnn_test",
    srcs = ["rnn.test.cc"],
    deps = [
        ":test_lib",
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

cc_test(
    name = "utils_test",
    srcs = ["utils.test.cc"],
    deps = [
        "//uchen:utils",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)
