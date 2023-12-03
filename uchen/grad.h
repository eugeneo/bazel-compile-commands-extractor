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

#include "uchen/backprop.h"
#include "uchen/loss.h"
#include "uchen/model.h"

namespace uchen {

namespace internal {

template <typename Model>
class Recorder {
 public:
  void operator()(const auto& model,
                  const typename Model::input_layer_t::input_t& input,
                  const typename Model::input_layer_t::output_t& output) {
    records_.emplace_back(
        std::make_unique<ModelRecord<
            typename std::remove_reference_t<decltype(model)>::input_layer_t>>(
            input));
  }

  std::valarray<float> ComputeParameterGradients(
      const Model& model, const std::valarray<float>& parameters,
      const std::valarray<float>& loss_gradients) {
    std::valarray<float> parameter_gradients(model.all_parameters_count());
    size_t last = parameter_gradients.size();
    std::pair<std::valarray<float>, std::valarray<float>> gradients;
    gradients.second = std::move(loss_gradients);

    for (auto it = records_.rbegin(); it != records_.rend(); ++it) {
      std::slice parameter_range(last - (*it)->parameter_count(),
                                 (*it)->parameter_count(), 1);
      gradients =
          (*it)->BackProp(parameters[parameter_range], gradients.second);
      size_t count = gradients.first.size();
      parameter_gradients[parameter_range] = std::move(gradients.first);
      last -= count;
    }
    std::string s;
    for (auto& p : parameter_gradients) {
      if (!s.empty()) {
        s += ", ";
      }
      s += std::to_string(p);
    }
    DLOG(INFO) << "Parameter gradients: " << s;
    return parameter_gradients;
  }

 private:
  class BackpropRecord {
   public:
    virtual ~BackpropRecord() = default;

    virtual std::pair<std::valarray<float>, std::valarray<float>> BackProp(
        const std::valarray<float>& parameters,
        const std::valarray<float>& gradients) const = 0;

    virtual size_t parameter_count() const = 0;
  };

  template <concepts::InputLayer L>
  class ModelRecord : public BackpropRecord {
   public:
    ModelRecord(const typename L::input_t& input) : input_(input) {}

    std::pair<std::valarray<float>, std::valarray<float>> BackProp(
        const std::valarray<float>& parameters,
        const std::valarray<float>& gradients) const {
      return {Backprop<L>::ParameterGradients(input_, gradients),
              Backprop<L>::InputGradients(input_, parameters, gradients)};
    }

    size_t parameter_count() const { return L::parameter_count; }

   private:
    typename L::input_t input_;
  };

  std::vector<std::unique_ptr<BackpropRecord>> records_;
};
}  // namespace internal

template <typename LF, typename Model>
concept LossFunction =
    requires(LF loss_fn, Model model, typename Model::output_t output,
             typename Model::output_t target) {
      { loss_fn(output, target) } -> std::convertible_to<float>;
      {
        loss_fn.gradient(output, target)
        } -> std::convertible_to<std::valarray<float>>;
    };

template <typename Model, LossFunction<Model> LossFn>
class GradientDescent {
 public:
  class TrainingTracker {
   public:
    class Iterator {
     public:
      Iterator(int iteration, float target_loss, GradientDescent* gd)
          : iteration_(iteration), target_loss_(target_loss), gd_(gd) {}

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
          loss_ = gd_->Step();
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
    };

    TrainingTracker(float target_loss, GradientDescent* gd)
        : target_loss_(target_loss), gd_(gd) {}

    Iterator begin() const { return Iterator(0, target_loss_, gd_); }
    Iterator end() const { return Iterator(-1, target_loss_, gd_); }

   private:
    float target_loss_;
    GradientDescent* gd_;
  };

  GradientDescent(Model m, LossFn loss_fn, float learning_rate)
      : model_(m),
        parameters_(m.all_parameters_count()),
        loss_fn_(loss_fn),
        learning_rate_(learning_rate) {}

  void SetTrainingData(
      std::vector<std::pair<typename Model::input_layer_t::input_t,
                            typename Model::output_t>>
          data_set,
      size_t batch_size = 1) {
    DCHECK_EQ(data_set.empty(), false);
    DCHECK_EQ(data_set.size() % batch_size, 0);
    DCHECK_GT(batch_size, 0);
    data_set_ = std::move(data_set);
    batch_size_ = batch_size;
  }

  void SeedParameters(float value) { parameters_ = value; }
  void SeedParameters(const std::function<float()>& seed) {
    for (size_t i = 0; i < parameters_.size(); ++i) {
      parameters_[i] = seed();
    }
  }

  std::valarray<float> ParameterValues() const { return parameters_; }

  TrainingTracker Train(float target_loss) {
    return TrainingTracker(target_loss, this);
  }

 private:
  float Step() {
    DCHECK_EQ(data_set_.empty(), false);
    std::valarray<float> losses(data_set_.size() / batch_size_);
    size_t i = 0;

    std::vector<int> a;
    std::begin(a);

    for (const auto& [input, target] : data_set_) {
      internal::Recorder<Model> recorder;
      auto output = model_.infer(&recorder, input, parameters_);
      losses[i++] = loss_fn_(output, target);
      auto gradient = loss_fn_.gradient(output, target);
      std::valarray<float> parameter_gradients =
          recorder.ComputeParameterGradients(model_, parameters_, gradient);
      parameters_ += parameter_gradients * learning_rate_;
      LOG(INFO) << losses[i - 1];
    }
    return losses.sum() / data_set_.size();
  }

  Model model_;
  std::vector<std::pair<typename Model::input_layer_t::input_t,
                        typename Model::output_t>>
      data_set_;
  std::valarray<float> parameters_;
  LossFn loss_fn_;
  float learning_rate_;
  size_t batch_size_ = 1;
};

}  // namespace uchen

#endif  // UCHEN_GRAD_H