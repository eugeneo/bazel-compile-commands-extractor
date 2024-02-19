#include "uchen/training/grad.h"

#include <algorithm>
#include <utility>
#include <vector>

#include "uchen/core.h"
#include "uchen/training/backprop.h"

namespace uchen::training {
namespace internal {

Gradients BackPass(
    std::valarray<float> output_gradients, size_t parameter_count,
    std::span<absl::AnyInvocable<Gradients(const std::valarray<float>&)>>
        backward_passes) {
  size_t last = parameter_count;
  std::valarray<float> parameter_gradients(0.f, parameter_count);
  for (auto it = backward_passes.rbegin(); it != backward_passes.rend(); ++it) {
    Gradients gradients = (*it)(output_gradients);
    output_gradients = gradients.input_gradients;
    last -= gradients.parameter_gradients.size();
    parameter_gradients[std::slice{last, gradients.parameter_gradients.size(),
                                   1}] = gradients.parameter_gradients;
  }
  return {.input_gradients = output_gradients,
          .parameter_gradients = parameter_gradients};
}

std::pair<std::valarray<float>, float> DoGeneration(
    std::span<std::vector<Backpropagator>> processors,
    std::valarray<float> parameters, float learning_rate) {
  DCHECK_EQ(processors.empty(), false);
  float last_loss = 0;
  for (auto& batch : processors) {
    std::valarray<float> batch_gradients(0.f, parameters.size());
    float loss = 0;
    for (auto& pass : batch) {
      const auto [gradients, l] = pass(parameters);
      loss += l;
      batch_gradients += gradients;
    }
    parameters += batch_gradients / batch.size() * learning_rate;
    last_loss = loss / batch.size();
  }
  return std::make_pair(parameters, last_loss);
}

}  // namespace internal

}  // namespace uchen::training