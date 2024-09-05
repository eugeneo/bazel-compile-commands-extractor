/*
BM_Linear<100, 200>         1137 ns         1137 ns       574866
BM_Linear<2500, 8>          2233 ns         2233 ns       318964
BM_Linear<8, 2500>          1505 ns         1505 ns       460403
BM_Linear<4000, 2000>    1329577 ns      1329568 ns          486
BM_Linear<1000000, 8>    1369289 ns      1369281 ns          471
BM_Linear<8, 1000000>    2493554 ns      2493547 ns          296
*/

#include "uchen/linear.h"

#include <array>
#include <cstddef>
#include <iterator>
#include <memory>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <benchmark/benchmark.h>

#include "absl/log/check.h"
#include "absl/log/globals.h"
#include "absl/log/initialize.h"

#include "uchen/layer_traits.h"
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
  constexpr size_t C =
      uchen::LayerTraits<decltype(layer), decltype(input)>::parameter_count;
  std::vector<float> parameter_data;
  std::copy(params->begin(), params->begin() + C,
            std::back_inserter(parameter_data));
  uchen::Parameters<C> parameters(parameter_data);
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