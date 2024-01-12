load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

# ABSL
http_archive(
    name = "com_google_absl",
    sha256 = "497ebdc3a4885d9209b9bd416e8c3f71e7a1fb8af249f6c2a80b7cbeefcd7e21",
    strip_prefix = "abseil-cpp-20230802.1",
    urls = ["https://github.com/abseil/abseil-cpp/archive/20230802.1.zip"],
)

# RE2 (the regular expression library used by GoogleTest)
http_archive(
    name = "com_googlesource_code_re2",  # 2023-03-17T11:36:51Z
    sha256 = "c34bbc4ab12550296c3e289bea6c722de027a5d96748789d76db37c79d9f7b05",
    strip_prefix = "re2-c042630ed8f94c32106d92a6a8deb192dabe558d",
    urls = ["https://github.com/google/re2/archive/c042630ed8f94c32106d92a6a8deb192dabe558d.zip"],
)

# Bazel Skylib.
http_archive(
    name = "bazel_skylib",  # 2023-05-31T19:24:07Z
    sha256 = "39d2545e45872672b284e96c4b97ff3766ce6b5ecebbb432ffed48b3095a9e9a",
    strip_prefix = "bazel-skylib-60241d2e06edf1f2e5846fd7340572bcab8ee84a",
    urls = ["https://github.com/bazelbuild/bazel-skylib/archive/60241d2e06edf1f2e5846fd7340572bcab8ee84a.zip"],
)

http_archive(
    name = "com_google_googletest",
    sha256 = "85d9fc60ca4aefde67274bcd79fa41deef0de1011b6ecf6fd89c922b602f1c90",
    strip_prefix = "googletest-7c07a863693b0c831f80473f7c6905d7e458682c",
    urls = ["https://github.com/google/googletest/archive/7c07a863693b0c831f80473f7c6905d7e458682c.zip"],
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
    sha256 = "4e54e689d138462b568b9b3c4f83248eb112dc5b973ef92c190d4c8c2b0a4a9a",
    strip_prefix = "bazel-compile-commands-extractor-ceeb5dbdefb8839a1e29cc242bc1fe755a43609c",

    # Replace the commit hash in both places (below) with the latest, rather than using the stale one here.
    # Even better, set up Renovate and let it do the work for you (see "Suggestion: Updates" in the README).
    url = "https://github.com/hedronvision/bazel-compile-commands-extractor/archive/ceeb5dbdefb8839a1e29cc242bc1fe755a43609c.tar.gz",

    # When you first run this tool, it'll recommend a sha256 hash to put here with a message like: "DEBUG: Rule 'hedron_compile_commands' indicated that a canonical reproducible form can be obtained by modifying arguments sha256 = ..."
)

load("@hedron_compile_commands//:workspace_setup.bzl", "hedron_compile_commands_setup")

hedron_compile_commands_setup()
