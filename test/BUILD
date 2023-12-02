cc_test(
    name = "gradientdescent_test",
    srcs = ["gradientdescent.test.cc"],
    deps = [
        "//uchen",
        "//uchen:tensor",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "index_test",
    srcs = ["index.test.cc"],
    deps = [
        "//uchen:tensor",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "iterator_test",
    srcs = ["iterator.test.cc"],
    deps = [
        "//uchen:tensor",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "linear_test",
    srcs = ["linear.test.cc"],
    deps = [
        "//uchen:v2",
        "//uchen:backprop",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "model_test",
    srcs = ["model.test.cc"],
    deps = [
        "//uchen:v2",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "multiplication_test",
    srcs = ["multiplication.test.cc"],
    deps = [
        ":test_lib",
        "//uchen:extras",
        "//uchen:tensor",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "operations_test",
    srcs = ["operations.test.cc"],
    deps = [
        "//uchen:extras",
        "//uchen:tensor",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "static_utils_test",
    srcs = ["static_utils.test.cc"],
    deps = [
        "//uchen:v2",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)


cc_test(
    name = "tensor_test",
    srcs = ["tensor.test.cc"],
    deps = [
        ":test_lib",
        "//uchen:extras",
        "//uchen:tensor",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "test_lib",
    testonly = True,
    hdrs = ["uchen_test_lib.h"],
    deps = [
        "@com_google_googletest//:gtest",
    ],
)
