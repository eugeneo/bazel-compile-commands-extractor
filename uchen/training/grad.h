#ifndef UCHEN_GRAD_H
#define UCHEN_GRAD_H

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <valarray>
#include <vector>

#include "absl/log/log.h"

#include "uchen/core.h"
#include "uchen/model.h"
#include "uchen/training/backprop.h"
#include "uchen/training/loss.h"
#include "uchen/utils.h"

namespace uchen::training {

namespace internal {

class GradientBuilder {
 public:
  template <typename L>
  void operator()(const L& layer, const typename L::input_t& input) {
    layer_records_.emplace_back(
        [=](const std::valarray<float>& parameter_values, size_t last_parameter,
            const std::valarray<float>& output_gradients) {
          size_t parameter_count =
              std::remove_reference_t<decltype(layer)>::parameter_count;
          std::slice parameter_range(last_parameter - parameter_count,
                                     parameter_count, 1);
          return std::make_pair(
              ComputeGradients(layer, input, parameter_values[parameter_range],
                               output_gradients),
              parameter_count);
        });
  }

  template <typename Model>
  std::valarray<float> GetParameterGradients(
      Model* model, std::valarray<float> output_gradients) {
    std::valarray<float> result(0.f, model->all_parameters_count());
    size_t last_parameter = result.size();
    std::valarray<float> parameters = model->GetParameters();
    for (auto it = layer_records_.rbegin(); it != layer_records_.rend(); ++it) {
      auto [gradients, parameter_count] =
          (*it)(parameters, last_parameter, output_gradients);
      output_gradients = gradients.input_gradients();
      result[std::slice(last_parameter - parameter_count, parameter_count, 1)] =
          std::move(gradients.parameter_gradients());
      last_parameter -= parameter_count;
    }
    return result;
  }

 private:
  std::vector<std::function<std::pair<Gradients, size_t>(
      const std::valarray<float>& parameter_values, size_t last_parameter,
      const std::valarray<float>& output_gradients)>>
      layer_records_;
};

}  // namespace internal

template <typename Model, typename LossFn>
class GradientDescent {
 public:
  class TrainingTracker {
   public:
    class Iterator {
     public:
      Iterator(int iteration, float target_loss, GradientDescent* gd,
               size_t batch_size)
          : iteration_(iteration),
            target_loss_(target_loss),
            gd_(gd),
            batch_size_(batch_size) {}

      bool operator==(const Iterator& rhs) const {
        if (rhs.iteration_ == -1) {
          return loss_ < target_loss_ || iteration_ == -1;
        }
        return iteration_ == rhs.iteration_;
      }

      bool operator!=(const Iterator& rhs) const { return !(*this == rhs); }

      Iterator& operator++() {
        if (needs_step_) {
          // Iter
          *(*this);
        }
        needs_step_ = true;
        ++iteration_;
        return *this;
      }

      Iterator& operator++(int) { return ++(*this); }

      std::pair<float, size_t> value() { return *(*this); }

      std::pair<float, size_t> operator*() {
        if (needs_step_) {
          loss_ = gd_->Step(batch_size_);
          needs_step_ = false;
        }
        return std::make_pair(loss_, iteration_);
      }

     private:
      bool needs_step_ = true;
      int iteration_;
      float target_loss_;
      float loss_ = std::numeric_limits<float>::max();
      GradientDescent* gd_;
      size_t batch_size_ = 1;
    };

    TrainingTracker(float target_loss, GradientDescent* gd, size_t batch_size)
        : target_loss_(target_loss), gd_(gd), batch_size_(batch_size) {}

    Iterator begin() const {
      return Iterator(0, target_loss_, gd_, batch_size_);
    }
    Iterator end() const {
      return Iterator(-1, target_loss_, gd_, batch_size_);
    }

   private:
    float target_loss_;
    GradientDescent* gd_;
    size_t batch_size_ = 1;
  };

  GradientDescent(Model* m, LossFn loss_fn, float learning_rate)
      : model_(m), loss_fn_(loss_fn), learning_rate_(learning_rate) {}

  void SetTrainingData(
      std::vector<std::pair<typename Model::template L<0>::input_t,
                            typename Model::output_t>>
          data_set) {
    DCHECK_EQ(data_set.empty(), false);
    data_set_ = std::move(data_set);
  }

  void SeedParameters(float value) {
    model_->SetParameters(std::valarray(value, model_->all_parameters_count()));
  }
  void SeedParameters(const std::valarray<float>& seed) {
    model_->SetParameters(seed);
  }
  void SeedParameters(const std::function<float()>& seed) {
    std::valarray<float> parameters(0.f, model_->all_parameters_count());
    for (size_t i = 0; i < parameters.size(); ++i) {
      parameters[i] = seed();
    }
    model_->SetParameters(parameters);
  }

  std::valarray<float> ParameterValues() const {
    return model_->GetParameters();
  }

  TrainingTracker Train(float target_loss, size_t batch_size) {
    return TrainingTracker(target_loss, this, batch_size);
  }

 private:
  float Step(size_t batch_size) {
    DCHECK_EQ(data_set_.empty(), false);
    std::valarray<float> parameter_gradients(0.f,
                                             model_->all_parameters_count());
    size_t batch = 0;
    float loss = 0;
    float last_loss = 0;
    std::vector<int> sample(data_set_.size());
    for (size_t i = 0; i < sample.size(); ++i) {
      sample[i] = i;
    }
    std::random_shuffle(sample.begin(), sample.end());
    for (int ind : sample) {
      const auto& [input, target] = data_set_[ind];
      internal::GradientBuilder recorder;
      auto output = model_->infer(&recorder, input);
      loss += loss_fn_(output, target);
      auto gradient = loss_fn_.gradient(output, target);
      auto temp = recorder.GetParameterGradients(model_, gradient);
      parameter_gradients += temp;
      ++batch;
      if (batch_size > 0 && batch == batch_size) {
        model_->SetParameters(model_->GetParameters() +
                              (parameter_gradients / batch) * learning_rate_);
        parameter_gradients = 0;
        batch = 0;
        last_loss = loss / batch_size;
        loss = 0;
      }
    }
    if (batch != 0) {
      std::valarray r = parameter_gradients / batch;
      model_->SetParameters(model_->GetParameters() +
                            (parameter_gradients / batch) * learning_rate_);
      return loss / batch;
    }
    return last_loss;
  }

  Model* model_;
  LossFn loss_fn_;
  float learning_rate_;
  std::vector<std::pair<typename Model::template L<0>::input_t,
                        typename Model::output_t>>
      data_set_;
};

}  // namespace uchen::training

#endif  // UCHEN_GRAD_H