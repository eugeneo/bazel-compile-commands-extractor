#ifndef UCHEN_TRAINING_BRAINSURGEON_TRAINING_PRINTER_H
#define UCHEN_TRAINING_BRAINSURGEON_TRAINING_PRINTER_H

#include <array>
#include <atomic>
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <valarray>
#include <vector>

#include "absl/status/status.h"

#include "uchen/core.h"
#include "uchen/layers.h"
#include "uchen/model.h"
#include "uchen/training/backprop.h"
#include "uchen/training/grad.h"

namespace uchen::training::brainsurgeon {

namespace internal {

struct Stats {
  float min;
  float max;
  size_t nans;
  size_t infs;
  size_t zeros;
  size_t count;

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const Stats& stats) {
    if (stats.count == 0) {
      sink.Append("empty");
    } else if (stats.nans > 0 | stats.infs > 0) {
      sink.Append(absl::StrFormat("%ld items, %ld nans, %ld infs", stats.count,
                                  stats.nans, stats.infs));
    } else {
      sink.Append(
          absl::StrFormat("len: %ld, min: %2.2f, max: %2.2f, zeroes: %ld",
                          stats.count, stats.min, stats.max, stats.zeros));
    }
  }
};

Stats GradientStats(const std::valarray<float>& gradients);

absl::Status ValidateGradients(absl::string_view label, const Stats& stats);

template <typename V>
std::string LayerLabel(
    const ::uchen::internal::ClampLayerDesc::ClampLayer<V>* /* layer */,
    size_t i) {
  return "Clamp";
}

template <typename Input, size_t Os>
std::string LayerLabel(const uchen::Linear<Input, Os>* /* layer */, size_t i) {
  return absl::StrFormat("Lin<%ld->%ld>", Input::elements, Os);
}

template <typename V>
std::string LayerLabel(const uchen::ElementWise<V, Relu>* /* layer */,
                       size_t i) {
  return "Relu";
}

template <typename V>
std::string LayerLabel(const uchen::ElementWise<V, Sigmoid>* /* layer */,
                       size_t i) {
  return "Sigmoid";
}

template <typename C, size_t V>
std::string LayerLabel(const uchen::Categories<C, V>* /* layer */, size_t i) {
  return "Categories";
}

template <typename Input>
std::string LayerLabel(
    size_t i, const uchen::internal::ClampLayerDesc::ClampLayer<Input>* clamp) {
  return "Clamp";
}

template <typename V>
std::string LayerLabel(const uchen::InputLayer<V>* /* input */, size_t i) {
  return "Input";
}

template <typename I, typename M, size_t HiddenState>
std::string LayerLabel(
    const uchen::internal::RnnLayer<I, M, HiddenState>* /* layer */, size_t
    /* ind */) {
  return "RNN";
}

std::string LayerLabel(const auto* /* layer */, size_t ind) {
  return absl::StrFormat("Layer %ld", ind);
}

class Deletable {
 public:
  ~Deletable() = default;
};

template <size_t Ind>
size_t LayerInd(const auto* model, const auto* layer) {
  if constexpr (Ind >= std::remove_pointer_t<decltype(model)>::kLayers) {
    return Ind;
  } else if (static_cast<const void*>(&model->template layer<Ind>()) == layer) {
    return Ind;
  } else {
    return LayerInd<Ind + 1>(model, layer);
  }
}

template <size_t L, typename Model>
void FillLayerLabels(const Model* model,
                     std::array<std::string, Model::kLayers>* labels) {
  if constexpr (L < Model::kLayers) {
    (*labels)[L] = LayerLabel(&model->template layer<L>(), L);
    FillLayerLabels<L + 1, Model>(model, labels);
  }
}

template <typename V, size_t C>
std::string ValueString(auto /*l*/, const uchen::Vector<V, C>& v) {
  constexpr int kMaxElements = 5;
  if constexpr (C <= kMaxElements) {
    return absl::StrFormat("%v", v);
  } else {
    std::stringstream ss;
    for (int i = 0; i < kMaxElements; i++) {
      ss << (i == 0 ? "" : ", ") << v[i];
    }
    return absl::StrFormat("V(%ld) {%v, ...}", C, ss.str());
  }
}

template <typename V, typename V1, size_t C>
std::string ValueString(const uchen::ElementWise<V1, Relu>* /* layer */,
                        const uchen::Vector<V, C>& v) {
  size_t count = 0;
  for (V v : v) {
    if (v == 0) {
      ++count;
    }
  }
  return absl::StrFormat("<%ld zeros>", count);
}

std::string ValueString(const auto /* layer */, char v) {
  return absl::StrFormat("%c (%d)", v, v);
}

template <typename C, size_t S>
std::string ValueString(auto l, const uchen::CategoricalResult<C, S>& result) {
  return absl::StrFormat("Chosen category: %s",
                         internal::ValueString(l, result.best_match()));
}

template <typename V>
std::string ValueString(auto /*l*/, const V& v) {
  if constexpr (std::is_integral_v<V>) {
    return absl::StrFormat("%d", v);
  } else {
    return absl::StrFormat("%v", v);
  }
}

}  // namespace internal

template <typename Model>
class ModelLogger;

class RootInterceptor {
 public:
  explicit RootInterceptor(std::string_view label) : label_(label) {}

  template <typename Model>
  ModelLogger<Model>* ForNestedModel(const Model* model) {
    auto logger = new ModelLogger<Model>(
        model, absl::StrFormat("%d@top", next_run_id_), this);
    next_run_id_ += 1;
    pass_loggers_.emplace_back(std::unique_ptr<internal::Deletable>(logger));
    return logger;
  }

  void ReportError(const absl::Status& status) {
    if (status_.ok()) {
      status_ = status;
    } else {
      status_ = absl::Status(status.code(), absl::StrCat(status.message(), "\n",
                                                         status_.message()));
    }
  }

  absl::Status status() const { return status_; }

 private:
  std::string label_;
  std::atomic_int next_run_id_ = 1;
  std::vector<std::unique_ptr<internal::Deletable>> pass_loggers_;
  absl::Status status_ = absl::OkStatus();
};

template <typename Model>
class ModelLogger : public internal::Deletable {
 public:
  explicit ModelLogger(const Model* model, std::string_view label,
                       RootInterceptor* root)
      : model_(model), label_(label), root_(root) {
    internal::FillLayerLabels<0, Model>(model, &layer_labels_);
  }

  void OnForwardPassDone(const auto* loss_fn, const auto& actual,
                         const auto& expected,
                         const std::valarray<float>& loss_gradient) {
    auto stats = internal::GradientStats(loss_gradient);
    auto status = internal::ValidateGradients("Loss", stats);
    if (!status.ok()) {
      root_->ReportError(status);
    }
    std::cout << Label() << "Forward pass done, actual: "
              << internal::ValueString(nullptr, actual)
              << " expected: " << internal::ValueString(nullptr, expected)
              << ", loss: " << (*loss_fn)(actual, expected) << "\n";
    std::cout << Label() << "Loss gradients: " << absl::StrCat(stats) << "\n";
  }

  void OnBackwardPassDone(const Gradients& gradients,
                          const std::valarray<float>& loss) const {
    // std::cout << Label()
    //           << " done, parameter gradients: " <<
    //           gradients.parameter_gradients
    //           << "done\n";
  }

  void OnLayerForwardPass(size_t layer, std::span<const float> params,
                          const auto& ret) const {
    // std::cout << Label(layer, ">>") << params.size() << "\n";
  }

  void OnLayerBackwardPass(size_t layer, const Gradients& gradients) const {
    std::string label =
        layer >= layer_labels_.size()
            ? absl::StrFormat("%ld of %ld ?", layer, layer_labels_.size())
            : absl::StrCat(layer, " ", layer_labels_[layer]);
    auto status = internal::ValidateGradients(
        label, internal::GradientStats(gradients.input_gradients));
    // absl::StrCat(layer_labels_[layer], ":inputs"), i);
    if (!status.ok()) {
      root_->ReportError(status);
    }
    status = internal::ValidateGradients(
        label, internal::GradientStats(gradients.parameter_gradients));
    if (!status.ok()) {
      root_->ReportError(status);
    }
    // auto stats = internal::GradientStats(gradients.parameter_gradients);
    std::cout << absl::StrCat(
        Label(layer, "<<"), internal::GradientStats(gradients.input_gradients),
        "\n");
  }

  template <typename M1>
  ModelLogger<M1>* ForNestedModel(const M1* model) {
    size_t ind = model->kLayers;
    nested_.emplace_back(
        std::unique_ptr<internal::Deletable>(new ModelLogger<M1>(
            model, absl::StrFormat("%s.%ld", label_, ind), root_)));
    return static_cast<ModelLogger<M1>*>(nested_.back().get());
  }

  void SetLayerContext(const auto* layer) {
    // std::cout << Label() << "For layer " << internal::LayerLabel(layer, 1)
    //           << "\n";
  }

  void SetRunContext(const auto& input, const auto& expected) {
    std::cout << Label() << input << ", target: " << expected << "\n";
  }

 private:
  std::string Label(size_t layer = Model::kLayers,
                    absl::string_view prefix = "  ") const {
    std::string layer_label;
    if (layer < Model::kLayers) {
      layer_label = absl::StrCat(layer, ":", layer_labels_[layer]);
    }
    return absl::StrFormat(
        "%s [ %s ] ", prefix,
        // std::string_view(absl::StrCat(label_, "                "))
        //     .substr(0, 12),
        std::string_view(
            absl::StrCat(layer_label, "                ").substr(0, 16)));
  }

  const Model* model_;
  std::string label_;
  std::vector<std::unique_ptr<internal::Deletable>> nested_;
  std::array<std::string, Model::kLayers> layer_labels_;
  RootInterceptor* root_;
};

}  // namespace uchen::training::brainsurgeon

#endif  // UCHEN_TRAINING_BRAINSURGEON_TRAINING_PRINTER_H