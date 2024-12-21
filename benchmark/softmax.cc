#include "uchen/math/softmax.h"

#include <cmath>
#include <cstddef>
#include <vector>

#include <benchmark/benchmark.h>

#include "uchen/math/matrix.h"

namespace {

constexpr size_t N = 1024;

void BM_Column(benchmark::State& state) {
  std::vector<float> input(N * N, 20);
  std::vector<float> output(N * N, 0);
  auto a = uchen::math::AsColumnMajorView<N, N>(std::span<const float>(input));
  for (auto _ : state) {
    uchen::math::AsColumnMajorView<N, N>(std::span<float>(output)) = Softmax(a);
    benchmark::DoNotOptimize(output[20]);
  }
}

void BM_Row(benchmark::State& state) {
  std::vector<float> input(N * N, 20);
  std::vector<float> output(N * N, 0);
  auto a = uchen::math::AsRowMajorView<N, N>(std::span<const float>(input));
  for (auto _ : state) {
    uchen::math::AsRowMajorView<N, N>(std::span<float>(output)) = Softmax(a);
    benchmark::DoNotOptimize(output[20]);
  }
}

void BM_Cross(benchmark::State& state) {
  std::vector<float> input(N * N, 20);
  std::vector<float> output(N * N, 0);
  auto a = uchen::math::AsRowMajorView<N, N>(std::span<const float>(input));
  for (auto _ : state) {
    uchen::math::AsColumnMajorView<N, N>(std::span<float>(output)) = Softmax(a);
    benchmark::DoNotOptimize(output[20]);
  }
}

/*
GCC:
-----------------------------------------------------
Benchmark           Time             CPU   Iterations
-----------------------------------------------------
BM_Column      894350 ns       953312 ns          725
BM_Row       21035533 ns     22422403 ns           31
BM_Cross     10001458 ns     10660809 ns           58

Clang:
-----------------------------------------------------
Benchmark           Time             CPU   Iterations
-----------------------------------------------------
BM_Column     1432443 ns      1455113 ns          471
BM_Row       22086310 ns     22976358 ns           31
BM_Cross     11404660 ns     12008418 ns           60
*/

BENCHMARK(BM_Column);
BENCHMARK(BM_Row);
BENCHMARK(BM_Cross);

}  // namespace

BENCHMARK_MAIN();