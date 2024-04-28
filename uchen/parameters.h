#ifndef UCHEN_CORE_H_
#define UCHEN_CORE_H_

#include <algorithm>
#include <cstddef>
#include <execution>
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
#include <valarray>
#include <vector>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"

#include "uchen/utils.h"

namespace uchen {

namespace impl {
template <typename Fn>
struct ParamBased;

}  // namespace impl

template <typename L>
using parameters_t = typename impl::ParamBased<decltype(&L::operator())>::type;

template <size_t Len>
  requires(Len >= 0)
class Parameters {
 public:
  using value_type = float;
  static constexpr size_t Size = Len;

  template <typename Store>
  explicit Parameters(Store parameters)
      : Parameters(std::span<const float, Len>(std::begin(*parameters), Len),
                   std::unique_ptr<internal::Deletable>(
                       new internal::DeletableHolder(std::move(parameters)))) {}
  Parameters(std::nullptr_t /* null */,
             std::span<const float, 0> /* nothing */) {}
  Parameters(auto parameters, std::span<const float, Len> data)
      : Parameters(data,
                   std::unique_ptr<internal::Deletable>(
                       new internal::DeletableHolder(std::move(parameters)))) {}
  Parameters(std::span<const float, Len> data,
             std::unique_ptr<internal::Deletable> data_ref)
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
    return Parameters<L>(data_.subspan(O).template first<L>(), ref_->Clone());
  }

  const float* data() const { return data_.data(); };

  operator std::span<const float, Len>() const { return data_; }

 private:
  std::span<const float, Len> data_;
  // Holds a ref to the data store so the span above does not outlive it
  std::unique_ptr<internal::Deletable> ref_;
};

template <typename Model>
class ModelParameters {
 private:
  template <size_t LI>
  static constexpr size_t layer_parameter_offset() {
    if constexpr (LI == 0) {
      return 0;
    } else {
      return parameters_t<typename Model::template L<LI - 1>>::Size +
             layer_parameter_offset<LI - 1>();
    }
  }

 public:
  using value_type = float;
  static constexpr size_t P = Model::all_parameters_count();

  // model parameter is for inference only, makes the code less crazy
  ModelParameters(const Model* model, const std::valarray<float>& parameters)
      : ModelParameters(
            model, std::span(std::begin(parameters), std::end(parameters))) {
    DCHECK_EQ(parameters_->size(), Model::all_parameters_count());
  }

  explicit ModelParameters(const Model* /* model */, float init = 0)
      : parameters_(std::make_shared<std::vector<float>>(
            Model::all_parameters_count(), init)) {}

  ModelParameters(const Model* /* model */, std::span<const float> parameters)
      : parameters_(std::make_shared<std::vector<float>>(parameters.begin(),
                                                         parameters.end())) {
    DCHECK_EQ(parameters_->size(), P);
  }

  ModelParameters(const Model* /* model */,
                  std::shared_ptr<const std::vector<float>> parameters)
      : parameters_(std::move(parameters)) {
    DCHECK_NE(parameters_, nullptr);
    DCHECK_EQ(parameters_->size(), Model::all_parameters_count());
  }

  auto begin() const { return std::begin(*parameters_); }
  auto end() const { return std::end(*parameters_); }

  std::span<const float, Model::all_parameters_count()> data() const {
    constexpr size_t P = Model::all_parameters_count();
    return std::span<const float, P>(std::begin(*parameters_), P);
  }

  template <size_t LI, typename L = typename Model::template L<LI>>
    requires(LI < Model::kLayers)
  parameters_t<L> layer_parameters() const {
    using P = parameters_t<L>;
    constexpr size_t C = P::Size;
    if constexpr (C == 0) {
      return Parameters<0>(nullptr, std::span<const float, 0>());
    } else {
      return P(parameters_,
               std::span(*parameters_)
                   .template subspan<layer_parameter_offset<LI>(), C>());
    }
  }

  std::shared_ptr<const std::vector<float>> store() const {
    return parameters_;
  }

 private:
  std::shared_ptr<const std::vector<float>> parameters_;
};

template <typename M>
ModelParameters<M> RandomParameters(const M* m, float min, float max,
                                    int seed) {
  int concurrency = std::max(std::thread::hardware_concurrency(), 4u);
  std::vector<std::vector<float>> data;
  data.reserve(concurrency);
  std::vector<std::thread> threads;
  for (size_t i = 0; i < concurrency; ++i) {
    data.emplace_back();
    threads.emplace_back(
        [](std::vector<float>* data, int seed, auto concurrency, auto min,
           auto max) {
          std::default_random_engine re(seed);
          std::uniform_real_distribution<float> dist(min, max);
          size_t count =
              ((M::all_parameters_count() + concurrency - 1) / concurrency);
          data->reserve(count);
          for (size_t i = 0; i < count; ++i) {
            data->emplace_back(dist(re));
          }
        },
        &data.back(), seed, concurrency, min, max);
  }
  for (auto& t : threads) {
    t.join();
  }
  auto result = std::make_shared<std::vector<float>>();
  result->reserve(data[0].size() * concurrency);
  for (const auto& d : data) {
    std::copy(d.begin(), d.end(), std::back_inserter(*result));
  }
  CHECK_GE(result->size(), M::all_parameters_count());
  result->resize(M::all_parameters_count());
  return ModelParameters(m, result);
}

namespace impl {

template <typename O, typename R, typename A1, typename A2>
struct ParamBased<R (O::*)(A1, A2) const> {
  using type = std::remove_cvref_t<A2>;
  static constexpr bool needs_parameters = true;
};

template <typename O, typename R, typename A1>
struct ParamBased<R (O::*)(A1) const> {
  using type = Parameters<0>;
  static constexpr bool needs_parameters = false;
};

}  // namespace impl

template <typename L>
constexpr bool needs_parameters_v =
    impl::ParamBased<decltype(&L::operator())>::needs_parameters;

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