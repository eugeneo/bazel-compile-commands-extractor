#ifndef UCHEN_OPERATIONS_H
#define UCHEN_OPERATIONS_H

#include <cstddef>
#include <type_traits>
#include <utility>

#include "absl/log/check.h"
#include "absl/strings/str_format.h"

#include "uchen/index.h"
#include "uchen/tensor.h"

namespace uchen {
namespace {

template <typename Store, size_t D1, size_t D2>
  requires(D1 > 0 && D2 > 0)
class FlatStore {
 public:
  explicit FlatStore(const internal::View<Store, D1, D2>& view) : view_(view) {}

  auto item(size_t index) -> decltype(std::declval<Store>().item(0)) {
    DCHECK(index >= 0 && index < D1 * D2)
        << absl::StrFormat("%d should be between 0 and %d", index, D1 * D2);
    return view_[index / D2][index % D2];
  }

  auto item(size_t index) const
      -> decltype(std::declval<std::add_const_t<Store>>().item(0)) {
    DCHECK(index >= 0 && index < D1 * D2)
        << absl::StrFormat("%d should be between 0 and %d", index, D1 * D2);
    return view_[IndexFromAbsolute<D2, D1>(index)];
  }

  bool operator==(const FlatStore& store) const { return view_ == store.view_; }

 private:
  internal::View<Store, D1, D2> view_;
};

template <typename Store, size_t D1, size_t D2>
  requires(D1 > 0 && D2 > 0)
class TransposedStore {
 public:
  explicit TransposedStore(const internal::View<Store, D1, D2>& view)
      : view_(view) {}

  auto item(size_t index) -> decltype(std::declval<Store>().item(0)) {
    auto ind = IndexFromAbsolute<D2, D1>(index);
    return view_[ind[1]][ind[0]];
  }

  auto item(size_t index) const
      -> decltype(std::declval<std::add_const_t<Store>>().item(0)) {
    auto ind = IndexFromAbsolute<D2, D1>(index);
    return view_[Index<D1, D2>({ind[1], ind[0]})];
  }

  bool operator==(const TransposedStore& store) const {
    return view_ == store.view_;
  }

 private:
  internal::View<Store, D1, D2> view_;
};

}  // namespace

template <typename Store, size_t D1, size_t D2>
  requires(D1 > 0 && D2 > 0)
auto Flatten(const internal::View<Store, D1, D2>& view) {
  return internal::View<FlatStore<Store, D1, D2>, D1 * D2>::MakeView(view);
}

template <typename Store, size_t D1, size_t D2>
  requires(D1 > 0 && D2 > 0)
auto Transpose(const internal::View<Store, D1, D2>& view) {
  return internal::View<TransposedStore<Store, D1, D2>, D2, D1>::MakeView(view);
}

}  // namespace uchen

#endif  // UCHEN_OPERATIONS_H