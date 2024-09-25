package(default_visibility = ["//visibility:public"])

cc_library(
    name = "matrix",
    srcs = [
        "matrix.cc",
        "matrix_iterator.cc",
    ],
    hdrs = [
        "matrix.h",
        "matrix_iterator.h",
    ],
    copts = [
        "-std=c++20",
        "-fno-exceptions",
        "-fno-rtti",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "@abseil-cpp//absl/strings:str_format",
    ],
)
