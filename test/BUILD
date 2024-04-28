cc_test(
    name = "layers_test",
    srcs = ["layers.test.cc"],
    deps = [
        ":test_lib",
        "//uchen:runtime",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:initialize",
        "@googletest//:gtest_main",
    ],
)

cc_test(
    name = "model_test",
    srcs = ["model.test.cc"],
    deps = [
        ":test_lib",
        "//uchen:runtime",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:initialize",
        "@googletest//:gtest_main",
    ],
)

cc_test(
    name = "parameters_test",
    srcs = ["parameters.test.cc"],
    deps = [
        ":test_lib",
        "//uchen:runtime",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:initialize",
        "@googletest//:gtest_main",
    ],
)

cc_test(
    name = "rnn_test",
    srcs = ["rnn.test.cc"],
    deps = [
        ":test_lib",
        "//uchen:runtime",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:initialize",
        "@googletest//:gtest_main",
    ],
)

cc_library(
    name = "test_lib",
    testonly = True,
    srcs = [],
    hdrs = ["test_lib.h"],
    visibility = ["//visibility:public"],
    deps = [
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "utils_test",
    srcs = ["utils.test.cc"],
    deps = [
        "//uchen:runtime",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:initialize",
        "@googletest//:gtest_main",
    ],
)
