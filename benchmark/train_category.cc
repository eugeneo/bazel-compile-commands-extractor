#include <string_view>
#include <utility>
#include <vector>

#include <benchmark/benchmark.h>

#include "uchen/layers.h"
#include "uchen/parameters.h"
#include "uchen/training/training.h"

constexpr std::string_view kPositive = "positive";
constexpr std::string_view kNegative = "negative";

constexpr uchen::Model model =
    uchen::layers::Input<uchen::Vector<float, 1>> | uchen::layers::Linear<5> |
    uchen::layers::Relu |
    uchen::layers::Categories(std::array{kNegative, kPositive});

static void BM_Train(benchmark::State& state) {
  uchen::ModelParameters parameters(
      &model,
      {0.384627f,  0.761345f, 0.920828f,  0.508303f,    0.0441102f, -0.712674f,
       0.443869f,  0.690705f, 0.445741f,  0.271055f,    -0.520066f, 0.275034f,
       -0.113698f, 0.692197f, -0.808566f, -0.00220008f, -0.474052f, -0.260813f,
       -0.736804f, 0.567592f, 0.382297f,  0.00242864f});

  const uchen::training::Training base(&model, parameters);

  uchen::training::TrainingData<typename decltype(model)::input_t,
                                typename decltype(model)::output_t::category_t>
      training_set = {
          {{-2}, kNegative},   {{2}, kPositive},   {{-5}, kNegative},
          {{5}, kPositive},    {{-10}, kNegative}, {{10}, kPositive},
          {{-0.7}, kNegative}, {{0.7}, kPositive},
      };

  uchen::training::TrainingData<typename decltype(model)::input_t,
                                typename decltype(model)::output_t::category_t>
      validation_set = {{{-2}, kNegative},   {{5}, kPositive},
                        {{-25}, kNegative},  {{25}, kPositive},
                        {{-0.7}, kNegative}, {{0.7}, kPositive}};

  for (auto _ : state) {
    uchen::training::Training training = base;
    size_t generation = 1;
    while (training.Loss(validation_set) > 0.5 && generation < 100) {
      training = training.Generation(training_set, .03);
    }
    benchmark::DoNotOptimize(model({-20}, training.parameters()));
  }
}

BENCHMARK(BM_Train);

BENCHMARK_MAIN();