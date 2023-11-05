#ifndef UCHEN_OPERATIONS_H
#define UCHEN_OPERATIONS_H

#include <cstddef>

#include "absl/log/check.h"
#include "absl/strings/str_format.h"

#include "uchen/index.h"
#include "uchen/value_holder.h"

namespace uchen {
namespace {

template <typename Store, typename V, size_t D1, size_t D2>
  requires(D1 > 0 && D2 > 0)
class FlatStore {
 public:
  explicit FlatStore(const internal::View<Store, V, D1, D2>& view)
      : view_(view) {}

  V& item(size_t index) {
    DCHECK(index >= 0 && index < D1 * D2)
        << absl::StrFormat("%d should be between 0 and %d", index, D1 * D2);
    return view_[index / D2][index % D2];
  }

 private:
  internal::View<Store, V, D1, D2> view_;
};

template <typename Store, typename V, size_t D1, size_t D2>
  requires(D1 > 0 && D2 > 0)
class TransposedStore {
 public:
  explicit TransposedStore(const internal::View<Store, V, D1, D2>& view)
      : view_(view) {}

  V& item(size_t index) {
    auto ind = IndexFromAbsolute<D2, D1>(index);
    return view_[ind[1]][ind[0]];
  }

 private:
  internal::View<Store, V, D1, D2> view_;
};

}  // namespace

template <typename Store, typename V, size_t D1, size_t D2>
  requires(D1 > 0 && D2 > 0)
auto Flatten(const internal::View<Store, V, D1, D2>& view) {
  using FS = FlatStore<Store, V, D1, D2>;
  return internal::View<FS, V, D1 * D2>(FS(view));
}

template <typename Store, typename V, size_t D1, size_t D2>
  requires(D1 > 0 && D2 > 0)
auto Transpose(const internal::View<Store, V, D1, D2>& view) {
  using TS = TransposedStore<Store, V, D1, D2>;
  return internal::View<TS, V, D2, D1>(TS(view));
}

}  // namespace uchen

#endif  // UCHEN_OPERATIONS_H