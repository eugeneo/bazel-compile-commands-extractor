cc_test(
    name = "backprop_test",
    srcs = ["backprop.test.cc"],
    deps = [
        "//test:test_lib",
        "//uchen:runtime",
        "//uchen/training",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "grad_test",
    srcs = ["grad.test.cc"],
    deps = [
        "//test:test_lib",
        "//uchen/training",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "grad_e2e_test",
    srcs = ["grad.e2e.test.cc"],
    deps = [
        "//uchen/training",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "loss_test",
    srcs = ["loss.test.cc"],
    deps = [
        "//test:test_lib",
        "//uchen:runtime",
        "//uchen/training",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "rnn_test",
    srcs = ["rnn.test.cc"],
    deps = [
        "//test:test_lib",
        "//uchen:runtime",
        "//uchen/training",
        "//uchen/training:rnn",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)
