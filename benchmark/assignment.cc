#include <array>
#include <memory>
#include <span>
#include <vector>

#include <benchmark/benchmark.h>

#include "absl/log/check.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"

#include "uchen/index.h"
#include "uchen/operations.h"
#include "uchen/tensor.h"

constexpr size_t kSize = 1000 * 1000;

template <size_t Size>
class Multiplier {
 public:
  Multiplier() {
    for (size_t i = 0; i < Size; ++i) {
      a1_[i] = static_cast<float>(rand());
      a2_[i] = static_cast<float>(rand());
    }
  }

  float mul() {
    float result = 0;
    for (size_t i = 0; i < Size; ++i) {
      result += a1_[i] * a2_[i];
    }
    return result;
  }

 private:
  std::array<float, Size> a1_;
  std::array<float, Size> a2_;
};

constexpr int incremental(const uchen::Index<10000, 10000>& index) {
  return index.absolute_index();
}

static void BM_Assign10000p2(benchmark::State& state) {
  uchen::Tensor<int, 10000, 10000> t1 =
      uchen::Generate(uchen::Generator<int, 10000, 10000>(incremental));
  auto a1 = std::make_unique<Multiplier<kSize>>();
  for (auto _ : state) {
    uchen::Tensor<int, 10000, 10000> t2 = t1;
    benchmark::DoNotOptimize(t2);
  }
}

static void BM_Assign10000p2Transposed(benchmark::State& state) {
  uchen::Tensor<int, 10000, 10000> t1 =
      uchen::Generate(uchen::Generator<int, 10000, 10000>(incremental));
  auto a1 = std::make_unique<Multiplier<kSize>>();
  for (auto _ : state) {
    uchen::Tensor<int, 10000, 10000> t2 = uchen::Transpose(t1);
    benchmark::DoNotOptimize(t2);
  }
}

static void BM_AssignToTransposed(benchmark::State& state) {
  uchen::Tensor<int, 10000, 10000> t1 =
      uchen::Generate(uchen::Generator<int, 10000, 10000>(incremental));
  auto a1 = std::make_unique<Multiplier<kSize>>();
  for (auto _ : state) {
    uchen::Tensor<int, 10000, 10000> t2;
    uchen::Transpose(t2) = t1;
    benchmark::DoNotOptimize(t2);
  }
}

static void BM_AssignTransposedToTransposed(benchmark::State& state) {
  uchen::Tensor<int, 10000, 10000> t1 =
      uchen::Generate(uchen::Generator<int, 10000, 10000>(incremental));
  auto a1 = std::make_unique<Multiplier<kSize>>();
  for (auto _ : state) {
    uchen::Tensor<int, 10000, 10000> t2;
    uchen::Transpose(t2) = uchen::Transpose(t1);
    benchmark::DoNotOptimize(t2);
  }
}

BENCHMARK(BM_Assign10000p2);
BENCHMARK(BM_Assign10000p2Transposed);
BENCHMARK(BM_AssignToTransposed);
BENCHMARK(BM_AssignTransposedToTransposed);

BENCHMARK_MAIN();