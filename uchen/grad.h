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
#include "uchen/static_utils.h"

namespace uchen {

namespace internal {

void LogArray(const std::valarray<float>& a) {
  std::ostringstream ss;
  ss << "{";
  bool first = true;
  for (auto& p : a) {
    if (!first) {
      ss << ", ";
    }
    ss << p;
    first = false;
  }
  ss << "}";
  LOG(INFO) << ss.str();
}

template <typename Model>
class Recorder {
 public:
  void operator()(const auto& model, const std::valarray<float>& input,
                  const std::valarray<float>& output) {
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
      DLOG(INFO) << "Parameter gradient count: " << (*it)->parameter_count()
                 << " left to discover: " << last;
      std::slice parameter_range(last - (*it)->parameter_count(),
                                 (*it)->parameter_count(), 1);
      gradients =
          (*it)->BackProp(parameters[parameter_range], gradients.second);
      size_t count = gradients.first.size();
      parameter_gradients[parameter_range] = std::move(gradients.first);
      last -= count;
    }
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

  template <v2::concepts::InputLayer L>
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

namespace loss {
template <typename Fn>
class LossFn {
 public:
  auto operator()(const auto& output, const auto& target) const {
    return Fn::apply(output, target);
  }

  auto gradient(const auto& output, const auto& target) const {
    return Fn::gradient(output, target);
  }
};

template <typename V>
constexpr LossFn<::uchen::SquaredLoss<V>> SquaredLoss;

}  // namespace loss

template <typename LossFn, typename... Layers>
class GradientDescent {
 public:
  using Model = v2::Model<Layers...>;

  class TrainingTracker {
   public:
    class Iterator {
     public:
      Iterator(int iteration, float target_loss, GradientDescent* gd)
          : iteration_(iteration), target_loss_(target_loss), gd_(gd) {
        loss_ = gd_->Step();
      }

      bool operator==(const Iterator& rhs) const {
        if (rhs.iteration_ == -1) {
          return loss_ < target_loss_ || iteration_ == -1;
        }
        return iteration_ == rhs.iteration_;
      }

      bool operator!=(const Iterator& rhs) const { return !(*this == rhs); }

      Iterator& operator++() {
        loss_ = gd_->Step();
        ++iteration_;
        return *this;
      }

      std::pair<float, size_t> operator*() const {
        return std::make_pair(loss_, iteration_);
      }

     private:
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
          batch) {
    batch_ = std::move(batch);
  }

  std::valarray<float> ParameterValues() const { return parameters_; }

  TrainingTracker Train(float target_loss) {
    return TrainingTracker(target_loss, this);
  }

 private:
  float Step() {
    std::valarray<float> losses(batch_.size());
    size_t i = 0;

    std::vector<int> a;
    std::begin(a);

    for (const auto& [input, target] : batch_) {
      internal::Recorder<Model> recorder;
      auto output = model_.infer(&recorder, input, parameters_);
      losses[i++] = loss_fn_(output, target);
      auto gradient = loss_fn_.gradient(output, target);
      std::valarray<float> parameter_gradients =
          recorder.ComputeParameterGradients(model_, parameters_, gradient);
      parameters_ += parameter_gradients * learning_rate_;
      internal::LogArray(parameters_);
    }
    return (losses * losses).sum() / batch_.size();
  }

  Model model_;
  std::vector<std::pair<typename Model::input_layer_t::input_t,
                        typename Model::output_t>>
      batch_;
  std::valarray<float> parameters_;
  LossFn loss_fn_;
  float learning_rate_;
};

}  // namespace uchen

#endif  // UCHEN_GRAD_H