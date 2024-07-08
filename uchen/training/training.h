#ifndef UCHEN_TRAINING_TRAINING_H
#define UCHEN_TRAINING_TRAINING_H

#include "uchen/parameters.h"
#include "uchen/training/loss.h"
#include "uchen/training/model_gradients.h"

namespace uchen::training {

template <typename Input, typename Expected>
class TrainingData {
 public:
  using value_type = std::pair<const Input, const Expected>;

  TrainingData(std::initializer_list<value_type> data) : data_store_(data) {
    span_ = *data_store_;
  }

  explicit TrainingData(std::span<value_type> data) : span_(data) {}

  bool empty() const { return span_.empty(); }

  auto begin() const { return span_.begin(); }

  auto end() const { return span_.end(); }

  size_t size() const { return span_.size(); }

 private:
  // In case the data is stored inline
  std::optional<std::vector<value_type>> data_store_;
  std::span<value_type> span_;  // Either inline or outside store
};

template <typename M,
          typename L = typename DefaultLoss<typename M::output_t>::type>
class Training {
 public:
  Training(const M* model, const ModelParameters<M>& parameters,
           L loss_fn = L())
      : model_(model), parameters_((parameters)), loss_fn_(loss_fn) {}

  template <typename I>
  double Loss(const TrainingData<I, typename L::value_type>& data_set) const {
    if (data_set.empty()) {
      return 0;
    }
    double loss = 0;
    for (const auto& [input, y_hat] : data_set) {
      const auto y = (*model_)(input, parameters_);
      loss += loss_fn_.Loss(y, y_hat);
    }
    return loss / data_set.size();
  }

  template <typename I>
  Training Generation(const TrainingData<I, typename L::value_type>& data_set,
                      float learning_rate, double* out_loss = nullptr) const {
    if (data_set.empty()) {
      if (out_loss != nullptr) {
        *out_loss = 0;
      }
      return *this;
    }
    double loss = 0;
    ParameterGradients gradients(model_);
    for (const auto& [input, y_hat] : data_set) {
      auto [per_run_gradients, per_run_loss] =
          ComputeParameterGradient(input, y_hat);
      loss += per_run_loss;
      gradients += per_run_gradients;
    }
    if (out_loss != nullptr) {
      *out_loss = loss / data_set.size();
    }
    return Training(
        model_, parameters_ - gradients * (learning_rate / data_set.size()));
  }

  ModelParameters<M> parameters() const { return parameters_; }

 private:
  template <typename Input>
  std::pair<ParameterGradients<M>, double> ComputeParameterGradient(
      const Input& input, const typename L::value_type& y_hat) const {
    ForwardPassResult fpr(model_, input, parameters_);
    return std::make_pair(
        fpr.CalculateParameterGradients(loss_fn_.Gradient(fpr.result(), y_hat))
            .second,
        loss_fn_.Loss(fpr.result(), y_hat));
  }

  const M* model_;
  ModelParameters<M> parameters_;
  L loss_fn_;
};

}  // namespace uchen::training

#endif  // UCHEN_TRAINING_TRAINING_H