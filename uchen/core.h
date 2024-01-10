#ifndef UCHEN_CORE_H_
#define UCHEN_CORE_H_

#include <cstddef>
#include <iostream>
#include <limits>
#include <ostream>
#include <type_traits>
#include <utility>
#include <valarray>

#include "absl/log/check.h"

namespace uchen {

namespace concepts {

template <typename V>
concept Arithmetic = std::is_arithmetic_v<V>;
}

template <typename V, size_t C>
  requires(C > 0)  // Might need to be dropped. I just like this check.
class Vector {
 public:
  using value_type = V;
  template <size_t T>
  using repeated_t = Vector<V, C * T>;
  constexpr static size_t elements = C;

  constexpr Vector() : values_(V{0}, C) {}

  constexpr Vector(const V& v) : values_(v, C){};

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

  V sum() const { return values_.sum(); }

  const std::valarray<V>& array() const { return values_; }

  template <size_t Elements>
  void Assign(size_t pos, const Vector<V, Elements>& vector) {
    DCHECK_LE(pos + Elements, C);
    values_[std::slice(pos, Elements, 1)] = vector.array();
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

//
// Data science!!!
// Returns an array that does not have zeroes. Makes it possible to divide
// by this value.
//
template <typename V>
auto NonZero(const V& array) {
  return array.apply([](typename V::value_type v) {
    return v == 0 ? std::numeric_limits<typename V::value_type>::min() : v;
  });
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

template <::uchen::concepts::Arithmetic V, size_t C>
struct tuple_size<::uchen::Vector<V, C>>
    : public std::integral_constant<size_t, C> {};

template <size_t I, uchen::concepts::Arithmetic V, size_t C>
  requires(I < C)
struct tuple_element<I, uchen::Vector<V, C>> {
  using type = V;
};

}  // namespace std

#endif  // UCHEN_CORE_H_