cc_binary(
    name = "delegation",
    srcs = ["delegation.cc"],
    deps = [
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:initialize",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_benchmark//:benchmark_main",
    ],
)

cc_binary(
    name = "softmax",
    srcs = ["softmax.cc"],
    deps = [
        "//uchen:runtime",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:initialize",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_benchmark//:benchmark_main",
    ],
)

cc_binary(
    name = "train_category",
    srcs = ["train_category.cc"],
    deps = [
        "//uchen:runtime",
        "//uchen/training",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:initialize",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_benchmark//:benchmark_main",
    ],
)
