cc_binary(
    name = "big_model",
    srcs = ["big_model.cc"],
    deps = [
        "//uchen:runtime",
        "//uchen/training",
        "@abseil-cpp//absl/functional:any_invocable",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/log:initialize",
        "@google_benchmark//:benchmark_main",
    ],
)

cc_binary(
    name = "delegation",
    srcs = ["delegation.cc"],
    deps = [
        "@abseil-cpp//absl/functional:any_invocable",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/log:initialize",
        "@google_benchmark//:benchmark_main",
    ],
)

cc_binary(
    name = "linear",
    srcs = ["linear.cc"],
    deps = [
        "//uchen:runtime",
        "@abseil-cpp//absl/functional:any_invocable",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/log:initialize",
        "@google_benchmark//:benchmark_main",
    ],
)

cc_binary(
    name = "rnn_names",
    srcs = ["rnn_names.cc"],
    deps = [
        "//datasets/names",
        "//experimental:rnn_names",
        "//uchen:runtime",
        "//uchen/training",
        "//uchen/training:rnn",
        "//uchen/training/brainsurgeon:training_printer",
        "@abseil-cpp//absl/functional:any_invocable",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/log:initialize",
        "@abseil-cpp//absl/status",
        "@google_benchmark//:benchmark_main",
    ],
)

cc_binary(
    name = "softmax",
    srcs = ["softmax.cc"],
    deps = [
        "//uchen:runtime",
        "@abseil-cpp//absl/functional:any_invocable",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/log:initialize",
        "@google_benchmark//:benchmark_main",
    ],
)

cc_binary(
    name = "train_category",
    srcs = ["train_category.cc"],
    deps = [
        "//uchen:runtime",
        "//uchen/training",
        "@abseil-cpp//absl/functional:any_invocable",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/log:initialize",
        "@google_benchmark//:benchmark_main",
    ],
)
