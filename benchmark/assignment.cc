#include <array>
#include <memory>
#include <span>
#include <vector>

#include <benchmark/benchmark.h>

#include "absl/log/check.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"

#include "uchen/extras.h"
#include "uchen/index.h"
#include "uchen/operations.h"
#include "uchen/tensor.h"

template <typename V, size_t D>
constexpr V incremental(const uchen::Index<D, D>& index) {
  return static_cast<V>(index.absolute_index());
}

template <typename V, size_t D>
static void BM_AssignDirect(benchmark::State& state) {
  uchen::Tensor<V, D, D> t1 =
      uchen::extras::Generate<V, D, D>(incremental<V, D>);
  for (auto _ : state) {
    uchen::Tensor<V, D, D> t2 = t1;
    benchmark::DoNotOptimize(t2);
  }
}

static void BM_Assign10000p2Transposed(benchmark::State& state) {
  uchen::Tensor<int, 10000, 10000> t1 =
      uchen::extras::Generate<int, 10000, 10000>(incremental<int, 10000>);
  for (auto _ : state) {
    uchen::Tensor<int, 10000, 10000> t2 = uchen::Transpose(t1);
    benchmark::DoNotOptimize(t2);
  }
}

static void BM_AssignToTransposed(benchmark::State& state) {
  uchen::Tensor<int, 10000, 10000> t1 =
      uchen::extras::Generate<int, 10000, 10000>(incremental<int, 10000>);
  for (auto _ : state) {
    uchen::Tensor<int, 10000, 10000> t2;
    uchen::Transpose(t2) = t1;
    benchmark::DoNotOptimize(t2);
  }
}

static void BM_AssignTransposedToTransposed(benchmark::State& state) {
  uchen::Tensor<int, 10000, 10000> t1 =
      uchen::extras::Generate<int, 10000, 10000>(incremental<int, 10000>);
  for (auto _ : state) {
    auto a = uchen::Transpose(uchen::Tensor<int, 10000, 10000>());
    a = uchen::Transpose(t1);
    benchmark::DoNotOptimize(a);
  }
}

BENCHMARK(BM_AssignDirect<int, 10>);
BENCHMARK(BM_AssignDirect<int, 100>);
BENCHMARK(BM_AssignDirect<int, 1000>);
BENCHMARK(BM_AssignDirect<int, 10000>);
BENCHMARK(BM_AssignDirect<uint, 10000>);
BENCHMARK(BM_AssignDirect<int8_t, 10000>);
BENCHMARK(BM_AssignDirect<int16_t, 10000>);
BENCHMARK(BM_AssignDirect<float, 10000>);
BENCHMARK(BM_AssignDirect<double, 10000>);
BENCHMARK(BM_Assign10000p2Transposed);
BENCHMARK(BM_AssignToTransposed);
BENCHMARK(BM_AssignTransposedToTransposed);

BENCHMARK_MAIN();