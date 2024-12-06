#include <cstddef>
#include <memory>

#include <benchmark/benchmark.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"  // IWYU pragma: keep

#include "uchen/math/matrix.h"

namespace uchen::math {

float Identity(size_t i) { return i; }

namespace {

void BM_SpeedOfLight(benchmark::State& state) {
  constexpr size_t N = 1024 * 1024;
  std::vector a(N, 1.f);
  std::vector c(N, 0.f);
  for (auto _ : state) {
    for (size_t i = 0; i < N; ++i) {
      c[i] = a[i] + Identity(i);
    }
    benchmark::DoNotOptimize(c[20]);
  }
}

void BM_Matrix(benchmark::State& state) {
  constexpr size_t N = 1024;
  auto a = MakeMatrix<N, N>(std::vector<float>(N, 1.f));
  auto b = MakeMatrix<N, N>(&Identity);
  auto c = std::make_unique<RowMajorMatrix<N, N>>();
  for (auto _ : state) {
    *c = a + b;
    benchmark::DoNotOptimize(c->GetRowMajor(20));
  }
}

/*
GCC:
BM_OptimalMul            1461973 ns      1580574 ns          444
Clang:
BM_OptimalMul            1593357 ns      1770386 ns          385
*/
void BM_MulRowByColumnToRow(benchmark::State& state) {
  constexpr size_t N = 256;
  RowMajorMatrix<N, N> a =
      MakeMatrix<N, N>([&](size_t i) { return static_cast<float>(i); });
  ColumnMajorMatrix<N, N> b = MakeMatrix<N, N>(
      [&](size_t r, size_t c) { return static_cast<float>(r == c); });
  for (auto _ : state) {
    RowMajorMatrix<N, N> c = a * b;
    benchmark::DoNotOptimize(c.GetRowMajor(20));
  }
}

/*
GCC:
BM_OptimalMulToColumn    1433332 ns      1549899 ns          448
Clang:
BM_OptimalMulToColumn    1601125 ns      1779030 ns          386
*/
void BM_MulRowToColumnToColumn(benchmark::State& state) {
  constexpr size_t N = 256;
  RowMajorMatrix<N, N> a =
      MakeMatrix<N, N>([&](size_t i) { return static_cast<float>(i); });
  ColumnMajorMatrix<N, N> b = MakeMatrix<N, N>(
      [&](size_t r, size_t c) { return static_cast<float>(r == c); });
  for (auto _ : state) {
    ColumnMajorMatrix<N, N> c = a * b;
    benchmark::DoNotOptimize(c.GetRowMajor(20));
  }
}

/*
GCC:
BM_MulColumnToColumnToColumn   17862776 ns     19277651 ns           35
Clang:
BM_MulColumnToColumnToColumn    1080980 ns      1179241 ns          592
*/
void BM_MulColumnToRowToColumn(benchmark::State& state) {
  constexpr size_t N = 255;
  ColumnMajorMatrix<N, N> a =
      MakeMatrix<N, N>([&](size_t i) { return static_cast<float>(i); });
  RowMajorMatrix<N, N> b = MakeMatrix<N, N>(
      [&](size_t r, size_t c) { return static_cast<float>(r == c); });
  for (auto _ : state) {
    ColumnMajorMatrix<N, N> c = a * b;
    benchmark::DoNotOptimize(c.GetRowMajor(20));
  }
}

void BM_MulColumnToColumnToColumn(benchmark::State& state) {
  constexpr size_t N = 255;
  ColumnMajorMatrix<N, N> a =
      MakeMatrix<N, N>([&](size_t i) { return static_cast<float>(i); });
  ColumnMajorMatrix<N, N> b = MakeMatrix<N, N>(
      [&](size_t r, size_t c) { return static_cast<float>(r == c); });
  for (auto _ : state) {
    ColumnMajorMatrix<N, N> c = a * b;
    benchmark::DoNotOptimize(c.GetRowMajor(20));
  }
}

//
// clang
// ----------------------------------------------------------
// Benchmark                Time             CPU   Iterations
// ----------------------------------------------------------
// BM_SpeedOfLight     867367 ns       932196 ns          698
// BM_Matrix           857477 ns       921573 ns          756
//

//
// GCC
// ----------------------------------------------------------
// Benchmark                Time             CPU   Iterations
// ----------------------------------------------------------
// BM_SpeedOfLight     545088 ns       551552 ns         1216
// BM_Matrix          4765111 ns      1401312 ns          511

BENCHMARK(BM_SpeedOfLight);
BENCHMARK(BM_Matrix);
BENCHMARK(BM_MulRowByColumnToRow);
BENCHMARK(BM_MulRowToColumnToColumn);
BENCHMARK(BM_MulColumnToRowToColumn);
BENCHMARK(BM_MulColumnToColumnToColumn);

}  // namespace
}  // namespace uchen::math

int main(int argc, char** argv) {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::benchmark::Initialize(&argc, argv);
  ::benchmark::RunSpecifiedBenchmarks();
  return 0;
}