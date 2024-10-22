cc_test(
    name = "matrix_test",
    size = "small",
    srcs = ["matrix.test.cc"],
    deps = [
        ":utils",
        "//uchen/math:matrix",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:initialize",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "matrix2_test",
    size = "small",
    srcs = ["matrix2.test.cc"],
    deps = [
        ":utils",
        "//uchen/math:matrix",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:initialize",
        "@googletest//:gtest",
    ],
)


cc_test(
    name = "matrix_arithmetics_test",
    size = "small",
    srcs = ["matrix-arithmetics.test.cc"],
    deps = [
        ":utils",
        "//uchen/math:matrix",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:initialize",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "utils",
    testonly = True,
    srcs = [],
    hdrs = ["matrix-utils.h"],
    visibility = ["//visibility:public"],
    deps = [
        "//uchen/math:matrix",
    ],
)
