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

}  // namespace uchen

namespace std {

template <typename T, size_t C>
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

// _Float16 does not have std::ostream::operator<< overload.
template <size_t C>
std::ostream& operator<<(std::ostream& os,
                         const uchen::Vector<_Float16, C>& vector) {
  os << vector.array().size() << "[";
  for (size_t i = 0; i < C; ++i) {
    os << static_cast<float>(vector[i]);
    if (i < C - 1) {
      os << ", ";
    }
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

}  // namespace std

#endif  // UCHEN_CORE_H_