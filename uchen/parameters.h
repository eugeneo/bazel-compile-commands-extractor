#ifndef UCHEN_CORE_H_
#define UCHEN_CORE_H_

#include <algorithm>
#include <cstddef>
#include <execution>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <random>
#include <span>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"

#include "uchen/layer_traits.h"
#include "uchen/memory.h"

namespace uchen {

template <size_t Len>
  requires(Len >= 0)
class Parameters {
 public:
  using value_type = float;
  static constexpr size_t Size = Len;

  Parameters(std::nullptr_t /* null */,
             std::span<const float, 0> /* nothing */) {}
  Parameters(std::span<const float> data,
             std::shared_ptr<const memory::Deletable> data_ref = nullptr)
      : data_(data), ref_(std::move(data_ref)) {}
  Parameters(const Parameters& other)
      : data_(other.data_), ref_(Len == 0 ? nullptr : other.ref_->Clone()) {}

  constexpr size_t size() const { return Len; }

  auto begin() const { return data_.begin(); }
  auto end() const { return data_.end(); }

  float operator[](size_t i) const {
    DCHECK_LT(i, data_.size());
    return data_[i];
  }

  float sum() const {
    float r = 0;
    for (float x : data_) {
      r += x;
    }
    return r;
  }

  template <size_t O, size_t L = Len - O>
    requires(O >= 0 && O + L <= Len)
  Parameters<L> starting() const {
    return Parameters<L>(data_.subspan(O).template first<L>(), ref_);
  }

  const float* data() const { return data_.data(); };

  operator std::span<const float, Len>() const { return data_; }

 private:
  std::span<const float, Len> data_;
  // Holds a ref to the data store so the span above does not outlive it
  std::shared_ptr<const memory::Deletable> ref_;
};

template <typename Model>
class ModelParameters {
 private:
  template <size_t LI>
  static constexpr size_t layer_parameter_offset() {
    if constexpr (LI == 0) {
      return 0;
    } else {
      return Model::template LayerParameters<LI - 1> +
             layer_parameter_offset<LI - 1>();
    }
  }

 public:
  using value_type = float;
  static constexpr size_t P = Model::all_parameters_count();

  ModelParameters(std::initializer_list<float> init)
      : parameters_(memory::ArrayStore<float, P>::NewInstance(init)) {}

  explicit ModelParameters(const Model* /* model */, float init = 0)
      : parameters_(memory::ArrayStore<
                    float, Model::all_parameters_count()>::NewInstance(init)) {}

  ModelParameters(const Model* /* model */, std::span<const float> parameters)
      : parameters_(memory::ArrayStore<float, P>::NewInstance(
            parameters.template first<Model::all_parameters_count()>())) {
    DCHECK_EQ(parameters_->data().size(), P);
  }

  ModelParameters(
      const Model* /* model */,
      std::shared_ptr<const memory::ArrayStore<float, P>> parameters)
      : parameters_(std::move(parameters)) {
    DCHECK_NE(parameters_, nullptr);
    DCHECK_EQ(parameters_->data().size(), Model::all_parameters_count());
  }

  auto begin() const { return parameters_->data().begin(); }
  auto end() const { return parameters_->data().end(); }

  std::span<const float, Model::all_parameters_count()> data() const {
    return parameters_->data();
  }

  template <size_t LI, typename L = typename Model::template L<LI>>
    requires(LI < Model::kLayers)
  Parameters<Model::template LayerParameters<LI>> layer_parameters() const {
    using P = Parameters<Model::template LayerParameters<LI>>;
    constexpr size_t C = P::Size;
    if constexpr (C == 0) {
      return Parameters<0>(nullptr, std::span<const float, 0>());
    } else {
      return P(parameters_->data()
                   .template subspan<layer_parameter_offset<LI>(), C>(),
               parameters_);
    }
  }

  std::shared_ptr<const memory::ArrayStore<float, P>> store() const {
    return parameters_;
  }

  constexpr size_t size() const { return P; }

 private:
  std::shared_ptr<const memory::ArrayStore<float, P>> parameters_;
};

template <typename M>
ModelParameters<M> RandomParameters(const M* m, float min, float max,
                                    int seed) {
  int concurrency = std::max(std::thread::hardware_concurrency(), 4u);
  auto store =
      memory::ArrayStore<float, M::all_parameters_count()>::NewInstance();
  std::span span = store->data();
  std::vector<std::thread> threads;
  for (size_t i = 0; i < concurrency; ++i) {
    size_t start = span.size() / concurrency * i;
    threads.emplace_back(
        [](std::span<float> data, int seed, auto concurrency, auto min,
           auto max) {
          std::default_random_engine re(seed);
          std::uniform_real_distribution<float> dist(min, max);
          for (size_t i = 0; i < data.size(); ++i) {
            data[i] = dist(re);
          }
        },
        span.subspan(start,
                     std::min(span.size() - start, span.size() / concurrency)),
        seed, concurrency, min, max);
  }
  for (auto& t : threads) {
    t.join();
  }
  return ModelParameters(m, std::move(store));
}

}  // namespace uchen

namespace std {

template <size_t Len>
std::ostream& operator<<(std::ostream& os,
                         const uchen::Parameters<Len>& parameters) {
  os << "Parameters<" << Len << ">[";
  for (size_t i = 0; i < Len; ++i) {
    os << parameters[i];
    if (i < Len - 1) {
      os << ", ";
    }
  }
  os << "]";
  return os;
}

template <typename M>
std::ostream& operator<<(std::ostream& os,
                         const uchen::ModelParameters<M>& parameters) {
  os << "ModelParameters<" << M::all_parameters_count() << ">[";
  bool first = true;
  for (const auto& p : parameters) {
    if (!first) {
      os << ", ";
    }
    first = false;
    os << p;
  }
  os << "]";
  return os;
}

}  // namespace std

#endif  // UCHEN_CORE_H_