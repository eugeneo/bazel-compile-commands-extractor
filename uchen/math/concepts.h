#ifndef UCHEN_MATH_CONCEPTS_H
#define UCHEN_MATH_CONCEPTS_H

#include <concepts>
#include <span>

namespace uchen::math {

template <typename Ind>
concept Indexable = requires(const Ind& i) {
  { i[0] } -> std::convertible_to<float>;
};

template <typename T>
concept Iterable = requires(T t) {
  { *t.begin() } -> std::convertible_to<float>;
  { t.end() } -> std::equality_comparable;
};

template <typename T>
concept Writable = requires(T t) {
  { t[0] } -> std::assignable_from<float>;
};

template <typename S>
concept ContinuousStore = std::convertible_to<S, std::span<const float>>;

}  // namespace uchen::math

#endif  // UCHEN_MATH_CONCEPTS_H