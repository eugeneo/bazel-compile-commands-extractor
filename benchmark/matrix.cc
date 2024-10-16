#include "uchen/math/matrix.h"

#include <sys/stat.h>

#include <cstddef>
#include <memory>
#include <type_traits>

#include <benchmark/benchmark.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"


namespace {

using uchen::math::ColumnMatrix;
using uchen::math::Matrix;
using uchen::math::RowMatrix;

template <bool B>
using L =
    std::conditional_t<B, uchen::math::RowMajor, uchen::math::ColumnMajor>;

template <bool RM>
using RowMajor =
    std::conditional_t<RM, uchen::math::RowMajor, uchen::math::ColumnMajor>;

template <size_t R, size_t C, bool RM>
auto MakeMatrix() {
  return std::make_unique<
      Matrix<R, C, RowMajor<RM>, uchen::math::impl::InlineData<R * C>>>();
}

template <size_t R, size_t C, bool... RM>
auto MakeMatrices() {
  return std::make_tuple(MakeMatrix<R, C, RM>()...);
}

/*
  448844 ns       466079 ns 1505
  4878970 ns      5066390 ns 136
*/
template <size_t C, size_t R, bool RM1, bool RM2>
static void Assign(benchmark::State& state) {
  auto [a, b] = MakeMatrices<C, R, RM1, RM2>();
  for (auto _ : state) {
    *a = *b;
    benchmark::DoNotOptimize(*a);
  }
}

/*
930455 ns       979434 ns 659
5182026 ns      5430324 ns 106
*/
template <size_t C, size_t R, bool RM1, bool RM2>
static void Add(benchmark::State& state) {
  auto [a, b] = MakeMatrices<C, R, RM1, RM2>();
  for (auto _ : state) {
    *a += *b;
    benchmark::DoNotOptimize(*a);
  }
}

/*
1042331 ns      1097106 ns 616
5300934 ns      5579957 ns 107
*/
template <size_t C, size_t R, bool RM1, bool RM2>
static void Add2(benchmark::State& state) {
  auto [a, b, c] = MakeMatrices<C, R, RM1, RM1, RM2>();
  for (auto _ : state) {
    *a += *b + *c;
    benchmark::DoNotOptimize(*a);
  }
}

/*
1055209 ns      1110754 ns 589
8662545 ns      9118458 ns 69
*/
template <size_t C, size_t R, bool RM1, bool RM2>
static void Add3(benchmark::State& state) {
  auto [a, b, c, d] = MakeMatrices<C, R, RM1, RM1, RM2, RM2>();
  for (auto _ : state) {
    *a += *b + *c + *d;
    benchmark::DoNotOptimize(*a);
  }
}

template <size_t C, size_t R, bool RM1, bool RM2, bool RM3>
static void MulAdd(benchmark::State& state) {
  auto [a, b, c, d] = MakeMatrices<C, R, RM1,  RM2, RM2, RM3>();
  for (auto _ : state) {
    *a = *b * *c + *d;
    benchmark::DoNotOptimize(*a);
  }
}

template <size_t C, size_t R, bool RM1, bool RM2>
static void Div(benchmark::State& state) {
  auto [a, b] = MakeMatrices<C, R, RM1, RM2>();
  for (auto _ : state) {
    *a = *b / 10;
    benchmark::DoNotOptimize(*a);
  }
}

}  // namespace

BENCHMARK(Assign<1024 * 2, 1024 * 2, true, true>);
BENCHMARK(Assign<1024 * 2, 1024 * 2, true, false>);
BENCHMARK(Add<1024 * 2, 1024 * 2, true, true>);
BENCHMARK(Add<1024 * 2, 1024 * 2, true, false>);
BENCHMARK(Add2<1024 * 2, 1024 * 2, true, true>);
BENCHMARK(Add2<1024 * 2, 1024 * 2, true, false>);
BENCHMARK(Add3<1024 * 2, 1024 * 2, true, true>);
BENCHMARK(Add3<1024 * 2, 1024 * 2, true, false>);

/*
Div<1024 * 2, 1024 * 2, true, true>         775933 ns       813331 ns 797
Div<1024 * 2, 1024 * 2, true, false>       4726994 ns      4954572 ns 138
*/
BENCHMARK(Div<1024 * 2, 1024 * 2, true, true>);
BENCHMARK(Div<1024 * 2, 1024 * 2, true, false>);

/*
MatrixMulAdd<512, 512, true, true, true>        35415762 ns     37012763 ns 19
MatrixMulAdd<512, 512, true, true, false>       35486347 ns     37086247 ns 19
MatrixMulAdd<512, 512, true, false, true>      393852830 ns    411610250 ns 2
MatrixMulAdd<512, 512, true, false, false>     393133044 ns    410860750 ns 2
*/
BENCHMARK(MulAdd<512, 512, true, true, true>);
BENCHMARK(MulAdd<512, 512, true, true, false>);
BENCHMARK(MulAdd<512, 512, true, false, true>);
BENCHMARK(MulAdd<512, 512, true, false, false>);

int main(int argc, char** argv) {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::benchmark::Initialize(&argc, argv);
  ::benchmark::RunSpecifiedBenchmarks();
}