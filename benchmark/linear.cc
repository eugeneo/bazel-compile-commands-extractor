/*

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
BM_Evaluation       89123338 ns     89123087 ns            8
BM_Grad           3027051687 ns   3023262100 ns            1
BM_InitParameters  748024368 ns    162044780 ns            5

*/

#include <array>
#include <memory>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <benchmark/benchmark.h>

#include "absl/log/check.h"
#include "absl/log/globals.h"
#include "absl/log/initialize.h"

#include "uchen/layers.h"
#include "uchen/model.h"
#include "uchen/parameters.h"

constexpr uchen::Model kModel = uchen::layers::Input<uchen::Vector<float, 1>> |
                                uchen::layers::Linear<1000000000>;
using M = std::remove_cv_t<decltype(kModel)>;
static uchen::ModelParameters<M>* params;

template <size_t Is, size_t Os, typename D = float>
static void BM_Linear(benchmark::State& state) {
  uchen::Linear<uchen::Vector<D, Is>, Os> layer;
  uchen::Vector<D, Is> input;
  uchen::parameters_t<decltype(layer)> parameters(params->store());
  for (auto _ : state) {
    benchmark::DoNotOptimize(layer(input, parameters));
  }
}

// BENCHMARK(BM_Linear<98, 200>);
// BENCHMARK(BM_Linear<100, 192>);
// BENCHMARK(BM_Linear<100, 193>);
// BENCHMARK(BM_Linear<100, 196>);
// BENCHMARK(BM_Linear<100, 199>);
// BENCHMARK(BM_Linear<4096, 8>);
// BENCHMARK(BM_Linear<2048, 16>);
// BENCHMARK(BM_Linear<1024, 32>);
// BENCHMARK(BM_Linear<512, 64>);
// BENCHMARK(BM_Linear<256, 128>);
// BENCHMARK(BM_Linear<128, 256>);
// BENCHMARK(BM_Linear<32, 1024>);
// BENCHMARK(BM_Linear<16, 2048>);
BENCHMARK(BM_Linear<100, 200>);
BENCHMARK(BM_Linear<2500, 8>);
BENCHMARK(BM_Linear<8, 2500>);
BENCHMARK(BM_Linear<4000, 2000>);
BENCHMARK(BM_Linear<1000000, 8>);
BENCHMARK(BM_Linear<8, 1000000>);
// BENCHMARK(BM_Linear<20000, 1>);
// BENCHMARK(BM_Linear<1, 10000>);

int main(int argc, char** argv) {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  // Unique ptr will cleanup afterwards.
  auto p = uchen::RandomParameters(&kModel, -1, 1, 42);
  params = &p;
  ::benchmark::Initialize(&argc, argv);
  ::benchmark::RunSpecifiedBenchmarks();
}