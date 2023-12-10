#ifndef UCHEN_CORE_H_
#define UCHEN_CORE_H_

#include <iostream>
#include <ostream>
#include <utility>
#include <valarray>

#include "absl/log/check.h"

namespace uchen {

namespace concepts {

template <typename V>

concept Arithmetic = std::is_arithmetic_v<V>;

}

template <concepts::Arithmetic V, size_t C>
class Vector {
 public:
  using value_type = V;
  constexpr static size_t elements = C;

  constexpr Vector() : values_(V{0}, C) {}

  constexpr Vector(std::initializer_list<V> init) : values_(init) {}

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

  template <typename Fn>
  auto apply(Fn&& fn) const {
    return Vector(values_.apply(std::forward<Fn>(fn)));
  }

  Vector& operator-=(const std::valarray<V>& valarray) {
    values_ -= valarray;
    return *this;
  }

  Vector& operator-=(const Vector& valarray) {
    values_ -= valarray.values_;
    return *this;
  }

  Vector& operator*=(const std::valarray<V>& valarray) {
    values_ *= valarray;
    return *this;
  }

  V sum() const { return values_.sum(); }

  std::valarray<V> array() const { return values_; }

 private:
  std::valarray<V> values_;
};

template <concepts::Arithmetic V, size_t C>
Vector<V, C> operator-(Vector<V, C> lhs, const std::valarray<V>& rhs) {
  return Vector<V, C>(lhs) -= rhs;
}

template <concepts::Arithmetic V, size_t C>
Vector<V, C> operator-(std::valarray<V> lhs, const Vector<V, C>& rhs) {
  return Vector<V, C>(lhs) -= rhs;
}

template <concepts::Arithmetic V, size_t C>
Vector<V, C> operator-(Vector<V, C> lhs, const Vector<V, C>& rhs) {
  return Vector<V, C>(lhs) -= rhs;
}

template <concepts::Arithmetic V, size_t C>
Vector<V, C> operator*(Vector<V, C> lhs, const std::valarray<V>& rhs) {
  return Vector<V, C>(lhs) *= rhs;
}

template <concepts::Arithmetic V, size_t C>
Vector<V, C> pow(const Vector<V, C>& lhs, int power) {
  return Vector<V, C>(pow(lhs.array(), power));
}

}  // namespace uchen

namespace std {

template <uchen::concepts::Arithmetic T, size_t C>
std::ostream& operator<<(std::ostream& os, const uchen::Vector<T, C>& vector) {
  os << vector.array().size() << "[";
  for (size_t i = 0; i < C; ++i) {
    os << vector[i];
    if (i < C - 1) {
      os << ", ";
    }
  }
  os << "]";
  return os;
}

}  // namespace std

#endif  // UCHEN_CORE_H_