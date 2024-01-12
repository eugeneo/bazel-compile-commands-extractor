cc_test(
    name = "embeddings_test",
    srcs = ["embeddings.test.cc"],
    deps = [
        "//uchen/input:text",
        "//uchen:runtime",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "tokenizer_test",
    srcs = ["tokenizer.test.cc"],
    data = ["data/test.cc"],
    deps = [
        "//uchen/input:text",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "text_e2e_test",
    srcs = ["text_e2e.test.cc"],
    deps = [
        "//uchen/input:text",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:initialize",
        "@com_google_googletest//:gtest_main",
    ],
)
