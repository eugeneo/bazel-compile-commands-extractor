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
  const uchen::training::Training base(
      &model, {&model, {0.384627,    0.761345,  0.920828,  0.508303,  0.0441102,
                        -0.712674,   0.443869,  0.690705,  0.445741,  0.271055,
                        -0.520066,   0.275034,  -0.113698, 0.692197,  -0.808566,
                        -0.00220008, -0.474052, -0.260813, -0.736804, 0.567592,
                        0.382297,    0.00242864}});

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