#ifndef UCHEN_VALUE_HOLDER_H_
#define UCHEN_VALUE_HOLDER_H_

#include <array>
#include <cstddef>
#include <span>

#include "absl/log/check.h"

namespace uchen::internal {
template <size_t Dim, size_t... Dims>
struct HolderTraits {
  constexpr static size_t size() { return Dim; }
  constexpr static size_t store_size() { return Dim * (Dims * ...); }
};

template <size_t Dim>
struct HolderTraits<Dim> {
  constexpr static size_t size() { return Dim; }
  constexpr static size_t store_size() { return Dim; }
};

template <typename V, size_t... Dims>
class ValueHolder {
 public:
  constexpr ValueHolder() {
    for (size_t i = 0; i < values_.size(); ++i) {
      values_[i] = V();
    }
  }

  constexpr ValueHolder(std::initializer_list<V> values) {
    size_t i = 0;
    for (const V& init : values) {
      values_[i++] = init;
      if (i == values_.size()) break;
    }
    for (; i < values_.size(); ++i) {
      values_[i] = 0;
    }
  }

  size_t size() const { return internal::HolderTraits<Dims...>::size(); }

  std::span<V, internal::HolderTraits<Dims...>::store_size()> store() {
    return values_;
  }

 private:
  std::array<V, internal::HolderTraits<Dims...>::store_size()> values_;
};

template <typename V, size_t Dim, size_t... Dims>
class View {
 public:
  using Store = std::span<V, Dim*(Dims*...)>;
  explicit View(Store store) : store_(store) {}

  Store store() { return store_; }

  size_t size() const { return Dim; }

 private:
  Store store_;
};

template <typename V, size_t Dim>
class View<V, Dim> {
 public:
  using Store = std::span<V, Dim>;
  explicit View(Store store) : store_(store) {}

  Store store() { return store_; }

  size_t size() const { return Dim; }

 private:
  Store store_;
};

template <typename Va, size_t D, size_t... Ds>
struct Ops {
  static View<Va, Ds...> Item(std::span<Va, D*(Ds*...)> store, size_t i) {
    DCHECK(i < store.size());
    constexpr size_t stride = (Ds * ...);
    return View<Va, Ds...>(
        std::span<Va, stride>(store.subspan(i * stride, stride)));
  }
};

template <typename Va, size_t D>
struct Ops<Va, D> {
  static Va& Item(std::span<Va, D> store, size_t i) {
    DCHECK(i < store.size());
    return store[i];
  }
};

template <typename V>
struct Ops2 {};

template <typename Va, size_t... Dims>
struct Ops2<ValueHolder<Va, Dims...>> {
  static auto Item(ValueHolder<Va, Dims...>& store, size_t i)
      -> decltype(Ops<Va, Dims...>::Item(store.store(), i)) {
    return Ops<Va, Dims...>::Item(store.store(), i);
  }

  static size_t Size(const ValueHolder<Va, Dims...>& store) {
    return store.size();
  }
};

}  // namespace uchen::internal

#endif  // UCHEN_VALUE_HOLDER_H_