#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <valarray>

#include <benchmark/benchmark.h>

#include "uchen/layers.h"

std::valarray<float> Softmax(const std::valarray<float>& weights) {
  // Double because the numbers can get big.
  std::valarray<float> exps = std::exp(weights);
  return exps / exps.sum();
}

static void BM_SoftmaxFloat(benchmark::State& state) {
  std::valarray weights(34.f, 5);
  for (auto _ : state) {
    benchmark::DoNotOptimize(Softmax(weights));
  }
}

static void BM_SoftmaxDouble(benchmark::State& state) {
  float v = 700;
  static const double max = std::log(std::numeric_limits<double>::max() / 100);
  uchen::CategoricalResult<float, std::string_view, 5> result(
      {"a", "b", "c", "d", "e"}, {v, v, v, v, v});
  std::cout << std::exp(max) * 100 << " "
            << std::log(std::numeric_limits<float>::max()) << std::endl;
  for (auto _ : state) {
    benchmark::DoNotOptimize(result.Softmax());
  }
}

template <typename V>
static void BM_Square(benchmark::State& state) {
  V v = V(3.0);
  for (auto _ : state) {
    benchmark::DoNotOptimize(v * v);
  }
}

BENCHMARK(BM_SoftmaxFloat);
BENCHMARK(BM_SoftmaxDouble);
BENCHMARK(BM_Square<_Float16>);
BENCHMARK(BM_Square<float>);
BENCHMARK(BM_Square<double>);
BENCHMARK(BM_Square<long double>);

BENCHMARK_MAIN();