load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

# ABSL
http_archive(
    name = "com_google_absl",
    sha256 = "edc6a93163af5b2a186d468717f6fe23653a5cb31a1e6932f0aba05af7d762e9",
    strip_prefix = "abseil-cpp-20240116.1",
    urls = ["https://github.com/abseil/abseil-cpp/archive/20240116.1.zip"],
)

# RE2 (the regular expression library used by GoogleTest)
http_archive(
    name = "com_googlesource_code_re2",  # 2023-03-17T11:36:51Z
    sha256 = "94152a1258a4e80f487ce9ae665ed87076f228c0695d57ad5d8712c7f8dd4975",
    strip_prefix = "re2-f9550c3f7207f946a45bbccd1814b12b136aae72",
    urls = ["https://github.com/google/re2/archive/f9550c3f7207f946a45bbccd1814b12b136aae72.zip"],
)

# Bazel Skylib.
http_archive(
    name = "bazel_skylib",  # 2023-05-31T19:24:07Z
    sha256 = "fc6142b76b7804729f245dc813609d2cd92588904839b8234fc874fc61f8e6db",
    strip_prefix = "bazel-skylib-e60cf0001fdc1500cf5ba2a6bf4ca0b46a1f725f",
    urls = ["https://github.com/bazelbuild/bazel-skylib/archive/e60cf0001fdc1500cf5ba2a6bf4ca0b46a1f725f.zip"],
)

http_archive(
    name = "com_google_googletest",
    sha256 = "989127e7c0e06c3132e1d90e2ec679bf4b8d03f0e7200006ffd1dd05aa16af27",
    strip_prefix = "googletest-6eb225cb8823c254d3a64549f2e1efad05c01757",
    urls = ["https://github.com/google/googletest/archive/6eb225cb8823c254d3a64549f2e1efad05c01757.zip"],
)

http_archive(
    name = "com_google_benchmark",
    sha256 = "abfc22e33e3594d0edf8eaddaf4d84a2ffc491ad74b6a7edc6e7a608f690e691",
    strip_prefix = "benchmark-1.8.3",
    urls = ["https://github.com/google/benchmark/archive/refs/tags/v1.8.3.zip"],
)

load("@com_google_benchmark//:bazel/benchmark_deps.bzl", "benchmark_deps")

benchmark_deps()

http_archive(
    name = "hedron_compile_commands",
    strip_prefix = "bazel-compile-commands-extractor-6d58fa6bf39f612304e55566fa628fd160b38177",

    # Replace the commit hash in both places (below) with the latest, rather than using the stale one here.
    # Even better, set up Renovate and let it do the work for you (see "Suggestion: Updates" in the README).
    url = "https://github.com/hedronvision/bazel-compile-commands-extractor/archive/6d58fa6bf39f612304e55566fa628fd160b38177.tar.gz",

    # When you first run this tool, it'll recommend a sha256 hash to put here with a message like: "DEBUG: Rule 'hedron_compile_commands' indicated that a canonical reproducible form can be obtained by modifying arguments sha256 = ..."
)

load("@hedron_compile_commands//:workspace_setup.bzl", "hedron_compile_commands_setup")

hedron_compile_commands_setup()
