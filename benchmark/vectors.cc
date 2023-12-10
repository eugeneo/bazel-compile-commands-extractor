#include <algorithm>
#include <array>
#include <cstddef>
#include <execution>
#include <iostream>
#include <iterator>
#include <memory>
#include <random>
#include <span>
#include <valarray>
#include <vector>

#include <benchmark/benchmark.h>

#include "absl/log/check.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"

#include "uchen/core.h"

constexpr size_t kSize = 100000000;

namespace {

std::vector<float> PrepareData() {
  std::vector<float> c;
  std::random_device rd;
  std::default_random_engine e1(rd());
  std::normal_distribution<float> uniform_dist(0, 100);
  std::mt19937 gen(rd());
  for (size_t i = 0; i < kSize; ++i) {
    c.emplace_back(uniform_dist(gen));
  }
  std::cout << "Data prepared" << std::endl;
  return c;
}

const auto data = PrepareData();

}  // namespace

template <size_t D, bool Parallel>
static void BM_ReluForEach(benchmark::State& state) {
  static_assert(D <= kSize && D > 0);
  auto span = std::span(data).first<D>();
  for (auto _ : state) {
    std::valarray<float> c1(span.data(), D);
    if constexpr (Parallel) {
      std::for_each(std::execution::par_unseq, std::begin(c1), std::end(c1),
                    [](auto& x) { x = x > 0 ? x : 0; });
    } else {
      std::for_each(std::execution::seq, std::begin(c1), std::end(c1),
                    [](auto& x) { x = x > 0 ? x : 0; });
    }
    benchmark::DoNotOptimize(c1[D / 2]);
  }
}

template <size_t D>
void BM_ValArraySum(benchmark::State& state) {
  static_assert(D <= kSize / 2 && D > 0);
  auto span = std::span(data).first<D>();
  for (auto _ : state) {
    std::valarray<float> c1(span.data(), D);
    std::valarray<float> c2(span.data(), D);
    c1 += c2;
    benchmark::DoNotOptimize(c1[D / 2]);
  }
}

template <size_t D>
void BM_VectorSum(benchmark::State& state) {
  static_assert(D <= kSize / 2 && D > 0);
  auto span = std::span(data).first<D>();
  for (auto _ : state) {
    std::vector<float> c1(span.subspan(0, D).begin(), span.subspan(0, D).end());
    std::vector<float> c2(span.subspan(D, D * 2).begin(),
                          span.subspan(D, D * 2).end());
    for (size_t i = 0; i < D; ++i) {
      c1[i] += c2[i];
    }
    benchmark::DoNotOptimize(c1[D / 2]);
  }
}

template <size_t D>
void BM_VectorFESum(benchmark::State& state) {
  static_assert(D <= kSize / 2 && D > 0);
  auto span = std::span(data).first<D>();
  for (auto _ : state) {
    std::vector<float> c1(span.subspan(0, D).begin(), span.subspan(0, D).end());
    std::vector<float> c2(span.subspan(D, D * 2).begin(),
                          span.subspan(D, D * 2).end());
    std::transform(c1.begin(), c1.end(), c2.begin(), c1.begin(),
                   [](auto& x, auto& y) { return x + y; });
    benchmark::DoNotOptimize(c1[D / 2]);
  }
}

template <size_t D>
void BM_ValArrayMul(benchmark::State& state) {
  static_assert(D <= kSize / 2 && D > 0);
  auto span = std::span(data).first<D>();
  for (auto _ : state) {
    std::valarray<float> c1(span.data(), D);
    std::valarray<float> c2(span.data() + D, D);
    c1 = c1 * 2.3f + c2;
    benchmark::DoNotOptimize(c1[D / 2]);
  }
}

template <size_t D>
void BM_VectorMul(benchmark::State& state) {
  static_assert(D <= kSize / 2 && D > 0);
  auto span = std::span(data).first<D>();
  for (auto _ : state) {
    std::vector<float> c1(span.subspan(0, D).begin(), span.subspan(0, D).end());
    std::vector<float> c2(span.subspan(D, D * 2).begin(),
                          span.subspan(D, D * 2).end());
    for (size_t i = 0; i < D; ++i) {
      c1[i] = c1[i] * 2.3f + c2[i];
    }
    benchmark::DoNotOptimize(c1[D / 2]);
  }
}

void BM_Relu1(benchmark::State& state) {
  for (auto _ : state) {
    std::valarray<float> c1(data.data(), kSize / 2);
    std::valarray<float> c2(data.data() + kSize / 2, kSize / 2);
    c1 = c1.apply([](auto& x) { return x > 0 ? 1.f : 0; });
    auto c3 = c1 * c2;
    benchmark::DoNotOptimize(c3[kSize / 4]);
  }
}

void BM_Relu2(benchmark::State& state) {
  for (auto _ : state) {
    std::valarray<float> c1(data.data(), kSize / 2);
    std::valarray<float> c2(data.data() + kSize / 2, kSize / 2);
    std::for_each(std::execution::par_unseq, std::begin(c1), std::end(c1),
                  [](auto& x) { x = x > 0 ? 1 : 0; });
    std::valarray<float> c3 = c1 * c2;
    benchmark::DoNotOptimize(c3[kSize / 4]);
  }
}

template <size_t C>
void BM_VectorSub(benchmark::State& state) {
  uchen::Vector<float, C> a(42.42f);
  uchen::Vector<float, C> b(-10.10f);
  uchen::Vector<float, C> c(4.2f);
  uchen::Vector<float, C> d(0.f);
  for (auto _ : state) {
    float e = (a.array() - b.array() - c.array()).sum();
    benchmark::DoNotOptimize(e);
  }
}

template <size_t C>
void BM_ValArraySub(benchmark::State& state) {
  std::valarray<float> a(42.42f, C);
  std::valarray<float> b(-10.10f, C);
  std::valarray<float> c(4.2f, C);
  std::valarray<float> d(0.f, C);
  for (auto _ : state) {
    float e = (a - b - c).sum();
    benchmark::DoNotOptimize(e);
  }
}

BENCHMARK(BM_ValArrayMul<100000>);
BENCHMARK(BM_VectorMul<100000>);
BENCHMARK(BM_ValArrayMul<10000000>);
BENCHMARK(BM_VectorMul<10000000>);
BENCHMARK(BM_Relu1);
BENCHMARK(BM_Relu2);
BENCHMARK(BM_VectorSub<100000>);
BENCHMARK(BM_ValArraySub<100000>);
BENCHMARK(BM_VectorSub<10000000>);
BENCHMARK(BM_ValArraySub<10000000>);

BENCHMARK_MAIN();