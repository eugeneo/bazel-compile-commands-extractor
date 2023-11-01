#include <array>
#include <memory>
#include <span>
#include <vector>

#include <benchmark/benchmark.h>

#include "absl/log/check.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"

constexpr size_t kSize = 1000 * 1000;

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
static void BM_ArrayMul(benchmark::State& state) {
  // state.PauseTiming();
  auto a1 = std::make_unique<Multiplier<kSize>>();
  // state.ResumeTiming();
  for (auto _ : state) {
    benchmark::DoNotOptimize(a1->mul());
  }
}

// Define another benchmark
static void BM_VectorMul(benchmark::State& state) {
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
    benchmark::DoNotOptimize(result);
  }
}

// Define another benchmark
static void BM_VectorMulSpan(benchmark::State& state) {
  std::vector<float> v1(kSize);
  std::vector<float> v2(kSize);
  // Fill vectors with random values
  for (size_t i = 0; i < v1.size(); ++i) {
    v1[i] = static_cast<float>(rand());
    v2[i] = static_cast<float>(rand());
  }
  for (auto _ : state) {
    benchmark::DoNotOptimize(Mul(v1, v2));
  }
}

BENCHMARK(BM_ArrayMul);
BENCHMARK(BM_VectorMul);
BENCHMARK(BM_VectorMulSpan);

BENCHMARK_MAIN();