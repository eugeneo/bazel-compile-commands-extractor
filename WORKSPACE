load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

# ABSL
http_archive(
    name = "com_google_absl",
    sha256 = "d0f9a580463375978f5ae4e04da39c3664bdaa23724b2f0bf00896a02bf801b9",
    strip_prefix = "abseil-cpp-20240116.0",
    urls = ["https://github.com/abseil/abseil-cpp/archive/20240116.0.zip"],
)

# RE2 (the regular expression library used by GoogleTest)
http_archive(
    name = "com_googlesource_code_re2",  # 2023-03-17T11:36:51Z
    sha256 = "6e9e85bef7cf7131f171f8328584612ce071439eaa0c6347609faf71c45ea555",
    strip_prefix = "re2-826ad10e58a042faf57d7c329b0fd0a04b797e0b",
    urls = ["https://github.com/google/re2/archive/826ad10e58a042faf57d7c329b0fd0a04b797e0b.zip"],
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
    sha256 = "d945aea6b277d607fbcd719aef4e1e159ddd24e1be7cd34c03bd8888b47ca079",
    strip_prefix = "googletest-6a5938233b6519ba99ddb7c7314d45d3fa877969",
    urls = ["https://github.com/google/googletest/archive/6a5938233b6519ba99ddb7c7314d45d3fa877969.zip"],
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
    sha256 = "6326c883350d86fc111a9c74d8268714144f910907884f4ab4080c17247333a5",
    strip_prefix = "bazel-compile-commands-extractor-199ca857b05a7a4dbb332e8d229158feb3f82638",

    # Replace the commit hash in both places (below) with the latest, rather than using the stale one here.
    # Even better, set up Renovate and let it do the work for you (see "Suggestion: Updates" in the README).
    url = "https://github.com/hedronvision/bazel-compile-commands-extractor/archive/199ca857b05a7a4dbb332e8d229158feb3f82638.tar.gz",

    # When you first run this tool, it'll recommend a sha256 hash to put here with a message like: "DEBUG: Rule 'hedron_compile_commands' indicated that a canonical reproducible form can be obtained by modifying arguments sha256 = ..."
)

load("@hedron_compile_commands//:workspace_setup.bzl", "hedron_compile_commands_setup")

hedron_compile_commands_setup()
