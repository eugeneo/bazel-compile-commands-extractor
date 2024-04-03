load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

# ABSL
http_archive(
    name = "com_google_absl",
    sha256 = "edc6a93163af5b2a186d468717f6fe23653a5cb31a1e6932f0aba05af7d762e9",
    strip_prefix = "abseil-cpp-20240116.1",
    urls = ["https://github.com/abseil/abseil-cpp/archive/20240116.1.zip"],
)

http_archive(
    name = "abseil-cpp",
    sha256 = "edc6a93163af5b2a186d468717f6fe23653a5cb31a1e6932f0aba05af7d762e9",
    strip_prefix = "abseil-cpp-20240116.1",
    urls = ["https://github.com/abseil/abseil-cpp/archive/20240116.1.zip"],
)

# RE2 (the regular expression library used by GoogleTest)
http_archive(
    name = "com_googlesource_code_re2",  # 2023-03-17T11:36:51Z
    sha256 = "bc8aebead9bae58bcb3f71d9e134a545a0eb13f97e1bddb172887842816e7025",
    strip_prefix = "re2-ac82d4f628a2045d89964ae11c48403d3b091af1",
    urls = ["https://github.com/google/re2/archive/ac82d4f628a2045d89964ae11c48403d3b091af1.zip"],
)

# Bazel Skylib.
http_archive(
    name = "bazel_skylib",  # 2023-05-31T19:24:07Z
    sha256 = "5677836b49847b95293086def90da381410f850c5e86bf615a707d3c3d0286ed",
    strip_prefix = "bazel-skylib-054ebf58f06f0ee219beb49708a75157525b8b59",
    urls = ["https://github.com/bazelbuild/bazel-skylib/archive/054ebf58f06f0ee219beb49708a75157525b8b59.zip"],
)

http_archive(
    name = "com_google_googletest",
    sha256 = "9e4d3cf86e1048a765a1dbf9a32ba2743cb953971bf511fcec0c16e3085f1093",
    strip_prefix = "googletest-c4fec74514a59e4501540a77703606910cb0ee60",
    urls = ["https://github.com/google/googletest/archive/c4fec74514a59e4501540a77703606910cb0ee60.zip"],
)

load ("@com_google_googletest//:fake_fuchsia_sdk.bzl", "fake_fuchsia_sdk");
fake_fuchsia_sdk(name = "fuchsia_sdk")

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
