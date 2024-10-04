/*
BM_Linear<100, 200>         1234 ns         1287 ns       535760
BM_Linear<2500, 8>         21924 ns         5363 ns       129795
BM_Linear<8, 2500>          1763 ns         1761 ns       399947
BM_Linear<4000, 2000>    1372382 ns      1371082 ns          513
BM_Linear<1000000, 8>    3000006 ns      2997185 ns          234
BM_Linear<8, 1000000>    2248145 ns      2246022 ns          314

M2
BM_Linear<100, 200>         3192 ns         3186 ns       220937
BM_Linear<2500, 8>          3195 ns         3151 ns       224583
BM_Linear<8, 2500>          1024 ns         1002 ns       698931
BM_Linear<4000, 2000>    5758479 ns      5590016 ns          125
BM_Linear<1000000, 8>    4347109 ns      4330687 ns          163
BM_Linear<8, 1000000>     680755 ns       673311 ns         1064
*/

#include "uchen/linear.h"

#include <cstddef>
#include <iterator>
#include <memory>
#include <type_traits>
#include <vector>

#include <benchmark/benchmark.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"

#include "uchen/layer_traits.h"
#include "uchen/layers.h"
#include "uchen/math/matrix.h"
#include "uchen/model.h"
#include "uchen/parameters.h"

constexpr uchen::Model kModel = uchen::layers::Input<uchen::Vector<float, 1>> |
                                uchen::layers::Linear<1000000000>;
using M = std::remove_cv_t<decltype(kModel)>;
static uchen::ModelParameters<M>* params;

template <size_t Is, size_t Os, typename D = float>
static void BM_Linear(benchmark::State& state) {
  auto ar = std::make_unique<uchen::math::ColumnMatrix<Os, 1>>();
  uchen::internal::InferenceLayerContext<uchen::math::ColumnMatrix<Os, 1>> ctx(
      ar.get());
  uchen::Linear<uchen::Vector<D, Is>, Os> layer;
  uchen::Vector<D, Is> input;
  constexpr size_t C =
      uchen::LayerTraits<decltype(layer), decltype(input)>::parameter_count;
  std::vector<float> parameter_data;
  std::copy(params->begin(), params->begin() + C,
            std::back_inserter(parameter_data));
  uchen::Parameters<C> parameters(parameter_data);
  for (auto _ : state) {
    benchmark::DoNotOptimize(layer(input, parameters, &ctx));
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