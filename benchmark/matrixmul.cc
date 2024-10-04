#include <sys/stat.h>

#include <array>
#include <memory>
#include <type_traits>

#include <benchmark/benchmark.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"

#include "uchen/math/matrix.h"
#include "uchen/text/attention.h"

namespace {

using uchen::math::ColumnMatrix;
using uchen::math::Matrix;
using uchen::math::RowMatrix;

template <bool B>
using L = std::conditional_t<B, uchen::math::MatrixLayout::Row,
                             uchen::math::MatrixLayout::Column>;

template <size_t T, size_t E, bool D1, bool D2, bool D3>
static void MatrixMul(benchmark::State& state) {
  auto data1 = std::make_unique<std::array<float, T * E>>();
  auto data2 = std::make_unique<std::array<float, E * E>>();
  Matrix s1 = uchen::math::AsMatrixView<T, E, L<D1>>(*data1);
  Matrix s2 = uchen::math::AsMatrixView<E, E, L<D2>>(*data2);
  Matrix<T, E, L<D3>, uchen::math::impl::InlineData<T * E>> s3;
  for (auto _ : state) {
    s3 = s1 * s2;
  }
  benchmark::DoNotOptimize(s3);
}

template <size_t Ts, size_t W>
static void Attention(benchmark::State& state) {
  auto inp = std::make_unique<std::array<float, Ts * W * 10>>();
  auto context =
      std::make_unique<uchen::text::impl::AttentionLayerContext<Ts, W>>();
  for (auto _ : state) {
    context->Calculate(
        {std::span<const float>(*inp).template first<Ts * W>(), nullptr},
        {*inp, nullptr});
  }
}

template <size_t R, size_t C, bool IRM, bool ORM>
static void Softmax(benchmark::State& state) {
  auto inp = std::make_unique<std::array<float, R * C>>();
  std::conditional_t<ORM, RowMatrix<R, C>, ColumnMatrix<R, C>> m;
  for (auto _ : state) {
    uchen::text::impl::Softmax(uchen::math::AsMatrixView<R, C, L<IRM>>(*inp),
                               m);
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
// MatrixMul<true, true, true>       8689184 ns      8707145 ns           75
// MatrixMul<true, true, false>      8075967 ns      8092755 ns           85
// MatrixMul<true, false, true>       829380 ns       831104 ns          800
// MatrixMul<true, false, false>      946785 ns       948748 ns          749
// MatrixMul<false, true, true>     22973108 ns     23020847 ns           30
// MatrixMul<false, true, false>     1410829 ns      1413762 ns          488
// MatrixMul<false, false, true>    19336350 ns     20383197 ns           34
// MatrixMul<false, false, false>    1296503 ns      1440532 ns          475
//
// M2
// MatrixMul<true, true, true>       4482260 ns      4360472 ns          161
// MatrixMul<true, true, false>      4721899 ns      4583463 ns          149
// MatrixMul<true, false, true>       795760 ns       779737 ns          910
// MatrixMul<true, false, false>      785776 ns       777341 ns          891
// MatrixMul<false, true, true>     14186579 ns     13862469 ns           49
// MatrixMul<false, true, false>    14270404 ns     14123020 ns           51
// MatrixMul<false, false, true>    14101454 ns     13992596 ns           52
// MatrixMul<false, false, false>   13538457 ns     13254673 ns           49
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
// Softmax<true, true>               4962351 ns      5513696 ns          125
// Softmax<false, false>             1464461 ns      1627181 ns          418
// Softmax<true, false>              3367877 ns      3742072 ns          190
// Softmax<false, true>              3106320 ns      3451473 ns          201
//
// M2
// Softmax<true, true>               3326134 ns      3274097 ns          216
// Softmax<false, false>              960266 ns       931285 ns          751
// Softmax<true, false>              1486267 ns      1464837 ns          473
// Softmax<false, true>              2605659 ns      2573586 ns          273
BENCHMARK(Softmax<1024, 512, true, true>);
BENCHMARK(Softmax<1024, 512, false, false>);
BENCHMARK(Softmax<1024, 512, true, false>);
BENCHMARK(Softmax<1024, 512, false, true>);
//
// Full attention layer
//
// Intel
// Attention<1024, 128>                         5327569 ns      5919524 ns 113
// M2
// Attention<1024, 128>                         5785825 ns      5743008 ns 122
BENCHMARK(Attention<1024, 128>);

int main(int argc, char** argv) {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::benchmark::Initialize(&argc, argv);
  ::benchmark::RunSpecifiedBenchmarks();
}