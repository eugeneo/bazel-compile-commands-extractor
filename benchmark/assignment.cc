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

constexpr int incremental(const uchen::Index<10000, 10000>& index) {
  return index.absolute_index();
}

static void BM_Assign10000p2(benchmark::State& state) {
  uchen::Tensor<int, 10000, 10000> t1 =
      uchen::extras::Generate<int, 10000, 10000>(incremental);
  for (auto _ : state) {
    uchen::Tensor<int, 10000, 10000> t2 = t1;
    benchmark::DoNotOptimize(t2);
  }
}

static void BM_Assign10000p2Transposed(benchmark::State& state) {
  uchen::Tensor<int, 10000, 10000> t1 =
      uchen::extras::Generate<int, 10000, 10000>(incremental);
  for (auto _ : state) {
    uchen::Tensor<int, 10000, 10000> t2 = uchen::Transpose(t1);
    benchmark::DoNotOptimize(t2);
  }
}

static void BM_AssignToTransposed(benchmark::State& state) {
  uchen::Tensor<int, 10000, 10000> t1 =
      uchen::extras::Generate<int, 10000, 10000>(incremental);
  for (auto _ : state) {
    uchen::Tensor<int, 10000, 10000> t2;
    uchen::Transpose(t2) = t1;
    benchmark::DoNotOptimize(t2);
  }
}

static void BM_AssignTransposedToTransposed(benchmark::State& state) {
  uchen::Tensor<int, 10000, 10000> t1 =
      uchen::extras::Generate<int, 10000, 10000>(incremental);
  for (auto _ : state) {
    auto a = uchen::Transpose(uchen::Tensor<int, 10000, 10000>());
    a = uchen::Transpose(t1);
    benchmark::DoNotOptimize(a);
  }
}

BENCHMARK(BM_Assign10000p2);
BENCHMARK(BM_Assign10000p2Transposed);
BENCHMARK(BM_AssignToTransposed);
BENCHMARK(BM_AssignTransposedToTransposed);

BENCHMARK_MAIN();