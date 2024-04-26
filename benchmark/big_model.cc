/*
-c opt --cxxopt="-march=native"

Run on (16 X 3792.01 MHz CPU s)
CPU Caches:
  L1 Data 32 KiB (x8)
  L1 Instruction 32 KiB (x8)
  L2 Unified 256 KiB (x8)
  L3 Unified 16384 KiB (x1)
Load Average: 0.88, 0.56, 0.51
------------------------------------------------------------
Benchmark                  Time             CPU   Iterations
------------------------------------------------------------
BM_Evaluation       17634118 ns     17634152 ns           40
BM_Grad            759249687 ns    759245400 ns            1
BM_InitParameters  736315012 ns     95704025 ns            8

CPU Caches:
  L1 Data 64 KiB
  L1 Instruction 128 KiB
  L2 Unified 4096 KiB (x10)
Load Average: 6.27, 3.20, 2.51
------------------------------------------------------------
Benchmark                  Time             CPU   Iterations
------------------------------------------------------------
BM_Evaluation        6957647 ns      6908722 ns           97
BM_Grad            462414459 ns    446643000 ns            2
BM_InitParameters  379484764 ns    209227333 ns            3

*/

#include <array>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <benchmark/benchmark.h>

#include "absl/log/check.h"
#include "absl/log/globals.h"
#include "absl/log/initialize.h"

#include "uchen/core.h"
#include "uchen/layers.h"
#include "uchen/training/grad.h"

template <size_t S>
constexpr auto BuildModel(auto m) {
  if constexpr (S == 0) {
    return m;
  } else {
    return BuildModel<S - 1>(m | uchen::layers::Linear<95 * 51>) |
           uchen::layers::Relu;
  }
}

constexpr auto m =
    BuildModel<5>(uchen::layers::Input<uchen::Vector<float, 1>>) |
    uchen::layers::Categories(std::array{1, 2, 3, 4, 5, 6, 7, 8, 9, 0});

using Model = std::remove_cv_t<decltype(m)>;

uchen::ModelParameters<Model>* params;

static void BM_Evaluation(benchmark::State& state) {
  for (auto _ : state) {
    benchmark::DoNotOptimize(m({1}, *params));
  }
}

static void BM_Grad(benchmark::State& state) {
  std::array<std::pair<const uchen::Vector<float, 1>, const int>, 1> data = {
      std::make_pair<const uchen::Vector<float, 1>, const int>({1}, 1)};
  for (auto _ : state) {
    uchen::training::GradientDescent gd(&m, data, data, 1);
    gd.set_parameters(*params);
    benchmark::DoNotOptimize(gd.Step(0.01));
  }
}

static void BM_InitParameters(benchmark::State& state) {
  for (auto _ : state) {
    benchmark::DoNotOptimize(uchen::RandomParameters(&m, -5, 5, 42));
  }
}

BENCHMARK(BM_Evaluation);
BENCHMARK(BM_Grad);
BENCHMARK(BM_InitParameters);

int main(int argc, char** argv) {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  LOG(INFO) << m.all_parameters_count() << " parameters";
  params =
      new uchen::ModelParameters<Model>(uchen::RandomParameters(&m, -5, 5, 42));
  ::benchmark::Initialize(&argc, argv);
  ::benchmark::RunSpecifiedBenchmarks();
  delete params;
}