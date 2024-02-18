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

}  // namespace internal

std::pair<std::valarray<float>, float> GradientDescent::Generation(
    const std::valarray<float>* parameters, float learning_rate) {
  DCHECK_EQ(processors_.empty(), false);
  float last_loss = 0;
  std::valarray<float> updated_parameters = *parameters;
  for (auto& batch : processors_) {
    std::valarray<float> batch_gradients(0.f, parameter_count_);
    float loss = 0;
    for (auto& pass : batch) {
      const auto [gradients, l] = pass(parameters);
      loss += l;
      batch_gradients += gradients * learning_rate;
    }
    updated_parameters += batch_gradients / batch.size();
    last_loss = loss / batch.size();
  }
  return std::make_pair(updated_parameters, last_loss);
}

}  // namespace uchen::training