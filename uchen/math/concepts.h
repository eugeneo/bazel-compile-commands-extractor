#ifndef UCHEN_MATH_CONCEPTS_H
#define UCHEN_MATH_CONCEPTS_H

#include <concepts>

namespace uchen::math {

template <typename Ind>
concept Indexable = requires(const Ind& i) {
  { i[0] } -> std::convertible_to<float>;
};

template <typename T>
concept Iterable = requires(T t) {
  { *t.begin() } -> std::convertible_to<float>;
  { t.end() };
};

}  // namespace uchen::math

#endif  // UCHEN_MATH_CONCEPTS_H