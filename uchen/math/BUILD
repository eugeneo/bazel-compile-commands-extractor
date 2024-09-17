package(default_visibility = ["//visibility:public"])

cc_library(
    name = "matrix",
    srcs = ["matrix.cc"],
    hdrs = [
        "matrix.h",
    ],
    copts = [
        "-std=c++20",
        "-fno-exceptions",
        "-fno-rtti",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "@abseil-cpp//absl/strings:str_format",
    ]
)
