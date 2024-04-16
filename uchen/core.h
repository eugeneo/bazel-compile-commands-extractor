#ifndef UCHEN_CORE_H_
#define UCHEN_CORE_H_

#include <cstddef>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <random>
#include <span>
#include <type_traits>
#include <utility>
#include <valarray>

#include "absl/log/check.h"
#include "absl/strings/str_format.h"

#include "uchen/utils.h"

namespace uchen {

template <typename V, size_t C>
  requires(C > 0)
class VectorSlice;

template <typename V, size_t C>
  requires(C > 0)
class ConstVectorSlice;

template <typename V, size_t C>
  requires(C > 0)  // Might need to be dropped. I just like this check.
class Vector {
 public:
  using value_type = V;
  template <size_t T>
  using repeated_t = Vector<V, C * T>;
  template <size_t T>
    requires(C % T == 0)
  using split_t = Vector<V, C / T>;
  template <size_t S>
  using with_size = Vector<V, S>;
  template <int S>
  using resize = Vector<V, C + S>;

  constexpr static size_t elements = C;

  constexpr Vector() : values_(V{0}, C) {}

  constexpr Vector(const V& v) : values_(v, C){};

  constexpr Vector(std::initializer_list<V> init) : values_(init) {
    DCHECK_EQ(init.size(), C);
  }

  constexpr explicit Vector(const std::valarray<V>& values) : values_(values) {}

  auto begin() const { return std::begin(values_); }
  auto end() const { return std::end(values_); }
  auto begin() { return std::begin(values_); }
  auto end() { return std::end(values_); }

  constexpr size_t size() const { return C; }

  auto operator[](std::slice i) { return values_[i]; }
  auto operator[](std::slice i) const { return values_[i]; }

  V operator[](size_t i) const { return values_[i]; }
  V& operator[](size_t i) { return values_[i]; }

  template <typename V1, size_t C1>
  bool operator==(const Vector<V1, C1>& other) const {
    if (C != C1) {
      return false;
    }
    for (size_t i = 0; i < C; ++i) {
      if (values_[i] != other.values_[i]) {
        return false;
      }
    }
    return true;
  }

  template <typename Fn>
  auto apply(Fn&& fn) const {
    Vector result;
    for (size_t i = 0; i < C; i++) {
      result[i] = fn(operator[](i));
    }
    return result;
  }

  V sum() const { return values_.sum(); }

  const std::valarray<V>& array() const { return values_; }

  template <size_t Elements>
  void Assign(size_t pos, const Vector<V, Elements>& vector) {
    DCHECK_LE(pos + Elements, C);
    values_[std::slice(pos, Elements, 1)] = vector.array();
  }

  template <size_t Count>
    requires(C % Count == 0 && Count > 0)
  std::vector<VectorSlice<V, C / Count>> split() {
    std::vector<VectorSlice<V, C / Count>> result;
    for (size_t i = 0; i < Count; ++i) {
      result.emplace_back(values_[std::slice(i * (C / Count), C / Count, 1)]);
    }
    return result;
  }

  template <size_t Count>
    requires(C % Count == 0 && Count > 0)
  std::vector<Vector<V, C / Count>> split() const {
    std::vector<Vector<V, C / Count>> result;
    for (size_t i = 0; i < Count; ++i) {
      result.emplace_back(values_[std::slice(i * (C / Count), C / Count, 1)]);
    }
    return result;
  }

  template <size_t D>
    requires(D >= 0 && D < C)
  std::pair<Vector<V, D>, Vector<V, C - D>> Split() const {
    return std::make_pair(Vector<V, D>(values_[std::slice(0, D, 1)]),
                          Vector<V, C - D>(values_[std::slice(D, C - D, 1)]));
  }

  template <size_t C1>
  Vector<V, C + C1> Join(const Vector<V, C1>& other) const {
    std::valarray<V> result(C + C1);
    result[std::slice(0, C, 1)] = values_;
    result[std::slice(C, C1, 1)] = other.array();
    return Vector<V, C + C1>(std::move(result));
  }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const Vector& category) {
    absl::Format(&sink, "V{");
    for (size_t i = 0; i < C; ++i) {
      absl::Format(&sink, "%v", static_cast<float>(category[i]));
      if (i < C - 1) {
        absl::Format(&sink, ", ");
      }
    }
    absl::Format(&sink, "}");
  }

  static Vector OneHot(size_t index) {
    Vector result;
    result[index] = 1;
    return result;
  }

  size_t ArgMax() const {
    size_t result = 0;
    for (size_t i = 1; i < C; ++i) {
      if (values_[i] > values_[result]) {
        result = i;
      }
    }
    return result;
  }

 private:
  std::valarray<V> values_;
};

template <size_t I, uchen::concepts::Arithmetic V, size_t C>
  requires(I < C)
constexpr const V get(const uchen::Vector<V, C>& vector) noexcept {
  return vector[I];
}

template <concepts::Arithmetic V, size_t C>
Vector<V, C> pow(const Vector<V, C>& lhs, int power) {
  return Vector<V, C>(pow(lhs.array(), power));
}

template <concepts::Arithmetic V, size_t C>
Vector<V, C> log(const Vector<V, C>& lhs) {
  return Vector<V, C>(log(lhs.array()));
}

template <typename V, size_t C>
  requires(C > 0)
class VectorSlice {
 public:
  explicit VectorSlice(std::slice_array<V> values) : values_(values) {}
  VectorSlice& operator=(const Vector<V, C>& other) {
    values_ = other.array();
    return *this;
  }

 private:
  std::slice_array<V> values_;
};

template <size_t Len>
  requires(Len >= 0)
class Parameters {
 public:
  using store_t = std::shared_ptr<const std::valarray<float>>;
  using value_type = typename store_t::element_type::value_type;

  explicit Parameters(store_t parameters, size_t offset = 0)
      : parameters_(parameters), offset_(offset) {
    DCHECK_GE(parameters == nullptr ? std::numeric_limits<size_t>::max()
                                    : parameters->size(),
              Len + offset);
  }

  constexpr size_t size() const { return Len; }

  auto begin() const { return Iterator(this, 0); }
  auto end() const { return Iterator(this, Len); }

  float operator[](size_t i) const {
    DCHECK_NE(parameters_, nullptr);
    DCHECK_LT(i + offset_, parameters_->size());
    return (*parameters_)[offset_ + i];
  }

  auto operator[](std::slice i) const {
    DCHECK_LT(i.start() + (i.size() * i.stride()) + offset_,
              parameters_->size());

    return (
        *parameters_)[std::slice(i.start() + offset_, i.size(), i.stride())];
  }

  float sum() const {
    return (*parameters_)[std::slice(offset_, Len, 1)].sum();
  }

  template <size_t O, size_t L = Len - O>
    requires(O >= 0 && O + L <= Len)
  Parameters<L> starting() const {
    return Parameters<L>(parameters_, O + offset_);
  }

  std::valarray<float> array() const {
    return (*parameters_)[std::slice(offset_, Len, 1)];
  }

  operator std::span<const float>() const {
    if constexpr (Len == 0) {
      return std::span<float>();
    } else {
      return std::span(std::begin(*parameters_) + offset_,
                       std::begin(*parameters_) + offset_ + Len);
    }
  }

 private:
  class Iterator {
   public:
    Iterator(const Parameters* parameters, size_t offset)
        : parameters_(parameters), offset_(offset) {}

    bool operator==(const Iterator& other) const {
      DCHECK_EQ(parameters_, other.parameters_);
      return offset_ == other.offset_;
    }

    Iterator& operator++() {
      ++offset_;
      return *this;
    }

    float operator*() const { return (*parameters_)[offset_]; }

   private:
    const Parameters* parameters_;
    size_t offset_;
  };

  store_t parameters_;
  size_t offset_ = 0;
};

template <typename Model>
class ModelParameters {
 public:
  using value_type = float;

  explicit ModelParameters()
      : parameters_(std::make_shared<std::valarray<float>>(
            Model::all_parameters_count())) {}

  // model parameter is for inference only, makes the code less crazy
  ModelParameters(const Model* /* model */,
                  const std::valarray<float>& parameters)
      : parameters_(std::make_shared<std::valarray<float>>(parameters)) {
    DCHECK_EQ(parameters_->size(), Model::all_parameters_count());
  }

  ModelParameters(const Model* model, float init)
      : ModelParameters(
            model, std::valarray<float>(init, Model::all_parameters_count())) {}

  ModelParameters(const Model* /* model */,
                  Parameters<Model::all_parameters_count()> parameters)
      : parameters_(
            std::make_shared<std::valarray<float>>(parameters.array())) {}

  auto begin() const { return std::begin(*parameters_); }
  auto end() const { return std::end(*parameters_); }

  const std::valarray<float>& array() const { return *parameters_; }
  std::valarray<float>& array() { return *parameters_; }

  template <size_t LI>
    requires(LI < Model::kLayers)
  Parameters<Model::template L<LI>::parameter_count> layer_parameters() const {
    if constexpr (Model::template L<LI>::parameter_count == 0) {
      return Parameters<0>(nullptr);
    } else {
      return Parameters<Model::all_parameters_count()>(parameters_)
          .template starting<ParameterCountUpto<LI>::value,
                             Model::template L<LI>::parameter_count>();
    }
  }

  ModelParameters& operator=(const std::valarray<float>& parameters) {
    *parameters_ = parameters;
    return *this;
  }

 private:
  template <size_t LI>
  struct ParameterCountUpto {
    static constexpr size_t value = Model::template L<LI - 1>::parameter_count +
                                    ParameterCountUpto<LI - 1>::value;
  };

  template <>
  struct ParameterCountUpto<0> {
    static constexpr size_t value = 0;
  };

  std::shared_ptr<std::valarray<float>> parameters_;
};

template <typename M>
ModelParameters<M> RandomParameters(const M* m, float min, float max,
                                    auto seed = std::random_device()) {
  std::default_random_engine re(seed);
  std::uniform_real_distribution<float> dist(min, max);
  std::valarray<float> result(M::all_parameters_count());
  for (size_t i = 0; i < M::all_parameters_count(); ++i) {
    result[i] = dist(re);
  }
  return {m, result};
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

template <typename V, size_t C>
struct tuple_size<::uchen::Vector<V, C>>
    : public std::integral_constant<size_t, C> {};

template <size_t I, typename V, size_t C>
  requires(I < C)
struct tuple_element<I, uchen::Vector<V, C>> {
  using type = V;
};

template <typename V, size_t C>
std::ostream& operator<<(std::ostream& os, const uchen::Vector<V, C>& vector) {
  os << absl::StrFormat("%v", vector);
  return os;
}

}  // namespace std

#endif  // UCHEN_CORE_H_