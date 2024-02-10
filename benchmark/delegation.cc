#include <array>
#include <cstddef>
#include <memory>
#include <random>
#include <span>
#include <vector>

#include <benchmark/benchmark.h>

#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"

class Delegate {
 public:
  virtual ~Delegate() = default;
  virtual void DoWork(size_t* accum) = 0;
};

class VirtualMethod : public Delegate {
 public:
  explicit VirtualMethod(size_t id) : id_(id) {}
  void DoWork(size_t* accum) override { *accum += id_; }

 private:
  size_t id_;
};

std::vector<std::unique_ptr<Delegate>> CreateDelegates(size_t count) {
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<size_t> dist(0, 1000);
  std::vector<std::unique_ptr<Delegate>> delegates;
  for (size_t i = 0; i < count; i++) {
    delegates.push_back(std::make_unique<VirtualMethod>(dist(gen)));
  }
  return delegates;
}

std::vector<absl::AnyInvocable<void(size_t*)>> CreateAnyInvocables(
    size_t count) {
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<size_t> dist(0, 1000);
  std::vector<absl::AnyInvocable<void(size_t*)>> delegates;
  for (size_t i = 0; i < count; i++) {
    delegates.emplace_back(
        [delegate = std::make_unique<VirtualMethod>(dist(gen))](size_t* accum) {
          delegate->DoWork(accum);
        });
  }
  return delegates;
}

static void BM_VirtualMethod(benchmark::State& state) {
  auto delegates = CreateDelegates(1000);
  size_t accum = 0;
  for (auto _ : state) {
    for (const auto& delegate : delegates) {
      delegate->DoWork(&accum);
    }
  }
  benchmark::DoNotOptimize(accum);
}

static void BM_AnyInvocable(benchmark::State& state) {
  auto delegates = CreateAnyInvocables(1000);
  size_t accum = 0;
  for (auto _ : state) {
    for (auto& delegate : delegates) {
      delegate(&accum);
    }
  }
  benchmark::DoNotOptimize(accum);
}

BENCHMARK(BM_VirtualMethod);
BENCHMARK(BM_AnyInvocable);

BENCHMARK_MAIN();