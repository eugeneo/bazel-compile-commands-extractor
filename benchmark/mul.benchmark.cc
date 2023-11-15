#include <array>
#include <memory>
#include <span>
#include <vector>

#include <benchmark/benchmark.h>

#include "absl/log/check.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"

#include "uchen/extras.h"
#include "uchen/multiplication.h"
#include "uchen/tensor.h"

constexpr size_t kSize = 1000 * 1000;
namespace uchen::benchmark {

static float Mul(std::span<float> v1, std::span<float> v2) {
  DCHECK_EQ(v1.size(), v2.size());
  float result = 0;
  for (size_t i = 0; i < v1.size(); ++i) {
    result += v1[i] * v2[i];
  }
  return result;
}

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

// Define another benchmark
static void BM_ArrayMul(::benchmark::State& state) {
  // state.PauseTiming();
  auto a1 = std::make_unique<Multiplier<kSize>>();
  // state.ResumeTiming();
  for (auto _ : state) {
    ::benchmark::DoNotOptimize(a1->mul());
  }
}

// Define another benchmark
static void BM_VectorMul(::benchmark::State& state) {
  std::vector<float> v1(kSize);
  std::vector<float> v2(kSize);
  // Fill vectors with random values
  for (size_t i = 0; i < v1.size(); ++i) {
    v1[i] = static_cast<float>(rand());
    v2[i] = static_cast<float>(rand());
  }
  for (auto _ : state) {
    float result = 0;
    for (size_t i = 0; i < v1.size(); ++i) {
      result += v1[i] * v2[i];
    }
    ::benchmark::DoNotOptimize(result);
  }
}

// Define another benchmark
static void BM_VectorMulSpan(::benchmark::State& state) {
  std::vector<float> v1(kSize);
  std::vector<float> v2(kSize);
  // Fill vectors with random values
  for (size_t i = 0; i < v1.size(); ++i) {
    v1[i] = static_cast<float>(rand());
    v2[i] = static_cast<float>(rand());
  }
  for (auto _ : state) {
    ::benchmark::DoNotOptimize(Mul(v1, v2));
  }
}

template <typename V1, typename V2, size_t D1, size_t DC, size_t D2>
static void BM_MatrixMul(::benchmark::State& state) {
  uchen::Tensor<V1, D1, DC> t1 = uchen::extras::Generate<V1, D1, DC>(
      [](auto ind) { return static_cast<V1>(rand()); });
  uchen::Tensor<V2, DC, D2> t2 = uchen::extras::Generate<V2, DC, D2>(
      [](auto ind) { return static_cast<V1>(rand()); });
  for (auto _ : state) {
    ::benchmark::DoNotOptimize(t1 * t2);
  }
}
}  // namespace uchen::benchmark

BENCHMARK(uchen::benchmark::BM_ArrayMul);
BENCHMARK(uchen::benchmark::BM_VectorMul);
BENCHMARK(uchen::benchmark::BM_VectorMulSpan);
BENCHMARK(uchen::benchmark::BM_MatrixMul<float, float, 1000, 200, 500>);
BENCHMARK(uchen::benchmark::BM_MatrixMul<int, int, 1000, 200, 500>);
BENCHMARK(uchen::benchmark::BM_MatrixMul<int16_t, int, 1000, 200, 500>);
BENCHMARK(uchen::benchmark::BM_MatrixMul<int16_t, int16_t, 1000, 200, 500>);
BENCHMARK(uchen::benchmark::BM_MatrixMul<int, int16_t, 1000, 200, 500>);

BENCHMARK_MAIN();