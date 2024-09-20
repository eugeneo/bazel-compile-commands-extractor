#include <sys/stat.h>

#include <memory>
#include <type_traits>
#include <vector>

#include <benchmark/benchmark.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"

#include "uchen/text/attention.h"

namespace {

template <size_t T, size_t E, bool D1, bool D2, bool D3>
static void MatrixMul(benchmark::State& state) {
  std::vector<float> data1(T * E, 1);
  std::vector<float> data2(E * E, 2);
  std::vector<float> inp(T * E);
  uchen::math::Matrix<T, E, D1, uchen::math::impl::ReadOnlyData<T * E>> s1{
      data1};
  uchen::math::Matrix<E, E, D2, uchen::math::impl::ReadOnlyData<E * E>> s2{
      data2};
  uchen::math::Matrix<T, E, D3, uchen::math::impl::InlineData<T * E>> s3;
  for (auto _ : state) {
    s3 = s1 * s2;
  }
  benchmark::DoNotOptimize(s3);
}

template <size_t Ts, size_t W>
static void Attention(benchmark::State& state) {
  std::vector<float> inp(Ts * W * 10);
  auto context =
      std::make_unique<uchen::text::impl::AttentionLayerContext<Ts, W>>();
  for (auto _ : state) {
    context->Calculate({std::span<const float, Ts * W>(inp), nullptr},
                       {inp, nullptr});
  }
}

template <size_t R, size_t C, bool InputRowMatrix, bool OutputRowMatrix>
static void Softmax(benchmark::State& state) {
  std::vector<float> inp(R * C);
  std::conditional_t<OutputRowMatrix, uchen::math::RowMatrix<R, C>,
                     uchen::math::ColumnMatrix<R, C>>
      m;
  using Inp =
      std::conditional_t<InputRowMatrix, uchen::math::RowMatrixView<R, C>,
                         uchen::math::ColumnMatrixView<R, C>>;
  for (auto _ : state) {
    uchen::text::impl::Softmax(Inp(inp), m);
  }
}

}  // namespace

//
// These numbers are for (eugeneo) workstation and are used to determine if
// there were any regressions
//
// Basic matrix multiplication
//
// Intel:
// MatrixMul<true, true, true>       8938244 ns      9341070 ns           73
// MatrixMul<true, true, false>      7928008 ns      8271660 ns           86
// MatrixMul<true, false, true>       910378 ns       935351 ns          820
// MatrixMul<true, false, false>      954830 ns       981023 ns          733
// MatrixMul<false, true, true>     22166944 ns     22775042 ns           31
// MatrixMul<false, true, false>    22268403 ns     22879052 ns           31
// MatrixMul<false, false, true>    19996987 ns     20545556 ns           34
// MatrixMul<false, false, false>   19924482 ns     20470982 ns           33
//
// M2
// MatrixMul<true, true, true>       4292635 ns      4270220 ns          164
// MatrixMul<true, true, false>      4368800 ns      4354944 ns          161
// MatrixMul<true, false, true>       770160 ns       766267 ns          891
// MatrixMul<true, false, false>      785158 ns       780336 ns          900
// MatrixMul<false, true, true>     14410438 ns     14392490 ns           49
// MatrixMul<false, true, false>    14108908 ns     14090490 ns           51
// MatrixMul<false, false, true>    12882458 ns     12868220 ns           50
// MatrixMul<false, false, false>   13232548 ns     13216558 ns           52
BENCHMARK(MatrixMul<1024, 128, true, true, true>);
BENCHMARK(MatrixMul<1024, 128, true, true, false>);
BENCHMARK(MatrixMul<1024, 128, true, false, true>);
BENCHMARK(MatrixMul<1024, 128, true, false, false>);
BENCHMARK(MatrixMul<1024, 128, false, true, true>);
BENCHMARK(MatrixMul<1024, 128, false, true, false>);
BENCHMARK(MatrixMul<1024, 128, false, false, true>);
BENCHMARK(MatrixMul<1024, 128, false, false, false>);
//
// Softmax with transposed input
//
// Intel
// Softmax<true, true>               5543567 ns      5695601 ns          121
// Softmax<false, false>             1639096 ns      1684063 ns          412
// Softmax<true, false>              3791407 ns      3895417 ns          187
// Softmax<false, true>              3489755 ns      3585479 ns          185
//
// M2
// Softmax<true, true>               3193718 ns      3187404 ns          218
// Softmax<false, false>              911531 ns       908668 ns          786
// Softmax<true, false>              1433161 ns      1431049 ns          487
// Softmax<false, true>              2555982 ns      2553734 ns          274
BENCHMARK(Softmax<1024, 512, true, true>);
BENCHMARK(Softmax<1024, 512, false, false>);
BENCHMARK(Softmax<1024, 512, true, false>);
BENCHMARK(Softmax<1024, 512, false, true>);
//
// Full attention layer
//
// Intel
// Attention<1024, 128>                         5443749 ns      5591674 ns 99
// M2
// Attention<1024, 128>                         4748398 ns      4742020 ns 148
BENCHMARK(Attention<1024, 128>);

int main(int argc, char** argv) {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::benchmark::Initialize(&argc, argv);
  ::benchmark::RunSpecifiedBenchmarks();
}