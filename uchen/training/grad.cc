#include "uchen/training/grad.h"

#include <algorithm>
#include <vector>

#include "uchen/training/backprop.h"

namespace uchen::training {
namespace internal {

Training::Iterator::Iterator(int iteration, float target_loss,
                             float learning_rate, GradientDescent* gd)
    : iteration_(iteration),
      target_loss_(target_loss),
      learning_rate_(learning_rate),
      gd_(gd) {}

bool Training::Iterator::operator==(const Iterator& rhs) const {
  if (rhs.iteration_ == -1) {
    return loss_ < target_loss_ || iteration_ == -1;
  }
  return iteration_ == rhs.iteration_;
}

Training::Iterator& Training::Iterator::operator++() {
  if (needs_step_) {
    *(*this);
  }
  needs_step_ = true;
  ++iteration_;
  return *this;
}

std::pair<float, size_t> Training::Iterator::operator*() {
  if (needs_step_) {
    loss_ = gd_->Generation(learning_rate_);
    needs_step_ = false;
  }
  return std::make_pair(loss_, iteration_);
}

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

float GradientDescent::Generation(float learning_rate) {
  DCHECK_EQ(processors_.empty(), false);
  float last_loss = 0;
  for (auto& batch : processors_) {
    std::valarray<float> parameter_gradients(0.f, model_->parameters_count());
    float loss = 0;
    for (auto& pass : batch) {
      const auto [gradients, l] = pass();
      loss += l;
      parameter_gradients += gradients;
    }
    model_->SetParameters(model_->GetParameters() +
                          (parameter_gradients * learning_rate / batch.size()));
    last_loss = loss / batch.size();
  }
  return last_loss;
}

}  // namespace uchen::training