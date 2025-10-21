#ifndef UCHEN_TRAINING_PARAMETER_GRADIENTS_H
#define UCHEN_TRAINING_PARAMETER_GRADIENTS_H

#include <algorithm>
#include <cstddef>
#include <memory>
#include <span>
#include <utility>

#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"

#include "uchen/memory.h"
#include "uchen/parameters.h"

namespace uchen::training {

template <typename Model>
class ParameterGradients {
 public:
  using value_type = float;
  constexpr static size_t elements = Model::all_parameters_count();

  ParameterGradients() {
    auto store = memory::ArrayStore<float, elements>::NewInstance();
    gradients_ = store->data();
    store_handle_ = std::move(store);
  }

  explicit ParameterGradients(const Model* /* inference */)
      : ParameterGradients() {}

  ParameterGradients(const Model* /*model*/, float init) {
    auto store = memory::ArrayStore<float, elements>::NewInstance(init);
    gradients_ = store->data();
    store_handle_ = std::move(store);
  }

  ParameterGradients(const Model* /* model */, std::span<float, elements> data,
                     std::shared_ptr<memory::Deletable> store_handle = nullptr)
      : gradients_(data), store_handle_(std::move(store_handle)) {}

  ParameterGradients(const ParameterGradients& /* other */) = delete;
  ParameterGradients(ParameterGradients&& /* other */) = default;

  ParameterGradients& operator=(ParameterGradients&& other) = default;

  template <size_t L>
  std::span<float, Model::template Traits<L>::parameter_count>
  layer_parameter_gradients() {
    return std::span(gradients_)
        .template subspan<ParametersUpTo<L>(),
                          Model::template Traits<L>::parameter_count>();
  }

  static constexpr size_t size() { return Model::all_parameters_count(); }

  auto begin() const { return gradients_.begin(); }
  auto end() const { return gradients_.end(); }

  float& operator[](size_t i) { return gradients_[i]; }
  const float operator[](size_t i) const { return gradients_[i]; }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const ParameterGradients& p) {
    absl::Format(&sink, "{ %s }", absl::StrJoin(p.gradients_, ", "));
  }

  ParameterGradients& operator+=(const ParameterGradients& other) {
    for (size_t i = 0; i < gradients_.size(); ++i) {
      gradients_[i] += other.gradients_[i];
    }
    return *this;
  }

  ParameterGradients& operator+=(std::span<const float> other) {
    CHECK_EQ(gradients_.size(), other.size());
    for (size_t i = 0; i < gradients_.size(); ++i) {
      gradients_[i] += other[i];
    }
    return *this;
  }

  ParameterGradients& operator*=(float f) {
    for (size_t i = 0; i < gradients_.size(); i++) {
      gradients_[i] *= f;
    }
    return *this;
  }

  ParameterGradients& operator/=(float f) {
    for (size_t i = 0; i < gradients_.size(); i++) {
      gradients_[i] /= f;
    }
    return *this;
  }

 private:
  template <size_t L>
  static constexpr size_t ParametersUpTo() {
    if constexpr (L == 0) {
      return 0;
    } else {
      return Model::template Traits<L - 1>::parameter_count +
             ParametersUpTo<L - 1>();
    }
  }

  std::span<float> gradients_;
  std::shared_ptr<uchen::memory::Deletable> store_handle_;
};

template <typename Model>
ParameterGradients<Model> operator+(ParameterGradients<Model> a,
                                    const ParameterGradients<Model>& b) {
  return a += b;
}

template <typename Model>
ParameterGradients<Model> operator/(ParameterGradients<Model> a, float b) {
  return a /= b;
}

template <typename Model>
ParameterGradients<Model> operator*(const ParameterGradients<Model>& a,
                                    float b) {
  ParameterGradients<Model> r;
  std::copy(a.begin(), a.end(), r.begin());
  r *= b;
  return r;
}

template <typename Model>
ParameterGradients<Model> operator-(ModelParameters<Model> a,
                                    const ModelParameters<Model>& b) {
  ParameterGradients<Model> gradients;
  std::span p1 = a.data();
  std::span p2 = b.data();
  for (size_t i = 0; i < Model::all_parameters_count(); ++i) {
    gradients[i] = p1[i] - p2[i];
  }
  return gradients;
}

template <typename Model>
ModelParameters<Model> operator+(const ModelParameters<Model>& parameters,
                                 const ParameterGradients<Model>& gradients) {
  auto result = ParametersCopy(parameters);
  std::span span = result->data();
  for (size_t i = 0; i < Model::all_parameters_count(); i++) {
    span[i] += gradients[i];
  }
  return ModelParameters<Model>(parameters.model(), result);
}

template <typename Model>
ModelParameters<Model> operator-(const ModelParameters<Model>& parameters,
                                 const ParameterGradients<Model>& gradients) {
  auto result = ParametersCopy(parameters);
  std::span span = result->data();
  for (size_t i = 0; i < Model::all_parameters_count(); i++) {
    span[i] -= gradients[i];
  }
  return ModelParameters<Model>(parameters.model(), std::move(result));
}

}  // namespace uchen::training

namespace std {

template <typename M>
std::ostream& operator<<(
    std::ostream& os, const uchen::training::ParameterGradients<M>& gradients) {
  os << absl::StrCat(gradients);
  return os;
}

}  // namespace std

#endif  // UCHEN_TRAINING_PARAMETER_GRADIENTS_H