cc_binary(
    name = "assignment",
    srcs = ["assignment.cc"],
    deps = [
        "//uchen:extras",
        "//uchen:tensor",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:initialize",
        "@com_google_benchmark//:benchmark_main",
    ],
)


cc_binary(
    name = "mul",
    srcs = ["mul.benchmark.cc"],
    deps = [
        "//uchen:extras",
        "//uchen:tensor",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:initialize",
        "@com_google_benchmark//:benchmark_main",
    ],
)

cc_binary(
    name = "vectors",
    srcs = ["vectors.cc"],
    deps = [
        "//uchen:extras",
        "//uchen:tensor",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:initialize",
        "@com_google_benchmark//:benchmark_main",
    ],
)
