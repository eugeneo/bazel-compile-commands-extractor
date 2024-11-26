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

}  // namespace
}  // namespace uchen::math

int main(int argc, char** argv) {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::benchmark::Initialize(&argc, argv);
  ::benchmark::RunSpecifiedBenchmarks();
  return 0;
}