#include "uchen/training/grad.h"

#include <algorithm>
#include <memory>
#include <utility>
#include <valarray>
#include <vector>

#include "uchen/core.h"
#include "uchen/training/backprop.h"

namespace uchen::training {
namespace internal {

Gradients BackPass(
    std::valarray<float> output_gradients, size_t parameter_count,
    std::span<absl::AnyInvocable<Gradients(std::valarray<float>&&)>>
        backward_passes) {
  size_t last = parameter_count;
  std::valarray<float> parameter_gradients(0.f, parameter_count);
  for (auto it = backward_passes.rbegin(); it != backward_passes.rend(); ++it) {
    Gradients gradients = (*it)(std::move(output_gradients));
    output_gradients = std::move(gradients.input_gradients);
    last -= gradients.parameter_gradients.size();
    parameter_gradients[std::slice{last, gradients.parameter_gradients.size(),
                                   1}] = gradients.parameter_gradients;
  }
  return {.input_gradients = output_gradients,
          .parameter_gradients = parameter_gradients};
}

std::shared_ptr<const std::vector<float>> DoGeneration(
    std::span<std::vector<Backpropagator>> processors,
    std::span<const float> parameters, float learning_rate,
    absl::AnyInvocable<void(const std::valarray<float>&)> on_gradient) {
  DCHECK_EQ(processors.empty(), false);
  std::valarray<float> parameter_gradients(0.f, parameters.size());
  for (auto& batch : processors) {
    std::valarray<float> batch_gradients(0.f, parameters.size());
    for (auto& pass : batch) {
      batch_gradients += pass(parameters);
    }
    parameter_gradients += batch_gradients / batch.size() * learning_rate;
  }
  on_gradient(parameter_gradients);
  std::shared_ptr<std::vector<float>> result =
      std::make_shared<std::vector<float>>();
  result->reserve(parameters.size());
  for (size_t i = 0; i < parameters.size(); ++i) {
    result->emplace_back(parameters[i] - parameter_gradients[i]);
  }
  return result;
}

}  // namespace internal

}  // namespace uchen::training