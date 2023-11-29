#ifndef UCHEN_MODEL_H_
#define UCHEN_MODEL_H_

#include <type_traits>

#include "uchen/tensor.h"

namespace uchen {

template <typename V>
concept Arithmetic = std::is_arithmetic_v<V>;

template <typename V>
concept Parameters =
    std::is_member_function_pointer_v<decltype(&V::operator[])>;

template <typename M>
concept Model = requires(M m) {
                  typename M::Output;
                  typename M::Input;
                  std::is_arithmetic_v<decltype(M::ParameterCount)>;
                };

template <typename S, size_t Dim>
class InputLayer {
 public:
  using Input = Tensor<S, Dim>;
  using Output = Tensor<S, Dim>;
  using Element = S;
  constexpr static size_t ParameterCount = 0;

  template <typename Ps>
  static Tensor<S, Dim> eval(const Tensor<S, Dim>& input, Ps* parameters) {
    return std::move(input);
  }
};

template <Arithmetic V>
class Parameter {
 public:
  Parameter() = default;

  explicit Parameter(V value) : value_(value) {}

  Parameter& operator*=(V rhs) {
    value_ *= rhs;
    return *this;
  }

  Parameter& operator+=(Parameter value) { return *this += *value; }

  Parameter& operator+=(V rhs) {
    value_ += rhs;
    return *this;
  }

  V operator*() const { return value_; }
  V& operator*() { return value_; }

  V value() const { return value_; }
  V& value() { return value_; }

 private:
  V value_;
};

template <Arithmetic V>
Parameter<V> operator*(Parameter<V> lhs, V rhs) {
  lhs *= rhs;
  return lhs;
}

template <Arithmetic V>
Parameter<V> operator*(V lhs, Parameter<V> rhs) {
  rhs *= lhs;
  return rhs;
}

template <Arithmetic V>
Parameter<V> operator+(Parameter<V> lhs, V rhs) {
  lhs += rhs;
  return lhs;
}

template <Arithmetic V>
Parameter<V> operator+(V lhs, Parameter<V> rhs) {
  rhs += lhs;
  return rhs;
}

}  // namespace uchen

#endif  // UCHEN_MODEL_H_