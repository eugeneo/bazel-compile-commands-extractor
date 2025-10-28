#ifndef UCHEN_TRAINING_ADAM_H
#define UCHEN_TRAINING_ADAM_H

#include <algorithm>

#include "uchen/training/parameter_gradients.h"

namespace uchen::training {

template <typename M>
class AdamOptimizer {
 public:
  explicit AdamOptimizer([[maybe_unused]] const M* model) : AdamOptimizer() {}

  AdamOptimizer(float beta1 = 0.9f, float beta2 = 0.999f, float eps = 1e-8f,
                ParameterGradients<M> m = {}, ParameterGradients<M> v = {},
                size_t step = 1)
      : beta1_(beta1),
        beta2_(beta2),
        eps_(eps),
        m_(std::move(m)),
        v_(std::move(v)),
        step_(step) {}

  AdamOptimizer(const AdamOptimizer& other)
      : AdamOptimizer(other.beta1_, other.beta2_, other.eps_, {}, {},
                      other.step_) {
    std::copy(other.m_.begin(), other.m_.end(), m_.begin());
    std::copy(other.v_.begin(), other.v_.end(), v_.begin());
  }
  AdamOptimizer(AdamOptimizer&& optimizer) = default;

  AdamOptimizer& operator=(const AdamOptimizer& other) = default;
  AdamOptimizer& operator=(AdamOptimizer&& other) = default;

  std::pair<ModelParameters<M>, AdamOptimizer<M>> operator()(
      const ModelParameters<M>& params, const ParameterGradients<M>& grads,
      size_t batch_size, float learning_rate) const {
    CHECK_GE(step_, 1u);
    ParameterGradients<M> m;
    ParameterGradients<M> v;
    ParameterGradients<M> deltas;  // update buffer

    const float lr_scaled = learning_rate;
    const float bias_correction1 =
        1.0f - std::pow(beta1_, static_cast<float>(step_));
    const float bias_correction2 =
        1.0f - std::pow(beta2_, static_cast<float>(step_));

    for (size_t i = 0; i < grads.size(); ++i) {
      float g = grads[i];

      // update biased moments
      m[i] = beta1_ * m_[i] + (1.0f - beta1_) * g;
      v[i] = beta2_ * v_[i] + (1.0f - beta2_) * (g * g);

      // bias correction
      float m_hat = m[i] / bias_correction1;
      float v_hat = v[i] / bias_correction2;

      // parameter delta
      deltas[i] = lr_scaled * m_hat / (std::sqrt(v_hat) + eps_);
    }
    // update params
    return {params - deltas, AdamOptimizer{beta1_, beta2_, eps_, std::move(m),
                                           std::move(v), step_ + 1}};
  }

  float beta1() const noexcept { return beta1_; }
  float beta2() const noexcept { return beta2_; }
  float eps() const noexcept { return eps_; }
  const std::span<const float> m() const noexcept { return m_; }
  const std::span<const float> v() const noexcept { return v_; }
  size_t step() const noexcept { return step_; }

 private:
  float beta1_, beta2_, eps_;
  ParameterGradients<M> m_;
  ParameterGradients<M> v_;
  size_t step_;
};

}  // namespace uchen::training

#endif  // UCHEN_TRAINING_ADAM_H