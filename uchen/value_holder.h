#ifndef UCHEN_VALUE_HOLDER_H_
#define UCHEN_VALUE_HOLDER_H_

#include <array>
#include <concepts>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <span>
#include <type_traits>
#include <vector>

#include "absl/log/check.h"

namespace uchen::internal {
namespace {

template <size_t... Dims>
  requires(sizeof...(Dims) > 0 && ((Dims > 0) && ...))
std::array<size_t, sizeof...(Dims)> FromAbsolute(size_t index) {
  std::array<size_t, sizeof...(Dims)> dimensions = {Dims...};
  std::array<size_t, sizeof...(Dims)> result;
  for (size_t i = dimensions.size(); i > 0; i--) {
    result[i - 1] = index % dimensions[i - 1];
    index /= dimensions[i - 1];
  }
  return result;
}

template <typename T, size_t Dim, size_t... Dims>
struct Initter {
  using InitList =
      std::initializer_list<typename Initter<T, Dims...>::InitList>;

  static void Init(std::vector<T>& data, size_t start, const InitList& init) {
    size_t i = 0;
    for (const auto& item : init) {
      Initter<T, Dims...>::Init(data, start + (i * (Dims * ...)), item);
      if (++i == Dim) break;
    }
  }
};

template <typename T, size_t Dim>
struct Initter<T, Dim> {
  using InitList = std::initializer_list<T>;

  static void Init(std::vector<T>& data, size_t index, const InitList& init) {
    size_t i = 0;
    for (const auto& item : init) {
      data[index + i] = std::move(item);
      if (++i == Dim) break;
    }
  }
};

template <typename Store, typename ValueType, size_t Dim, size_t... Dims>
class View;

template <typename Store, typename ValueType, size_t Dim, size_t... Dims>
struct ValueGetter {
  using ItemType = View<Store, ValueType, Dims...>;
  static auto value(Store values, size_t index);
};

template <typename Store, typename ValueType, size_t Dim>
struct ValueGetter<Store, ValueType, Dim> {
  using ItemType = ValueType&;
  static ItemType& value(Store store, size_t index) {
    return store.item(index);
  }
};

template <typename Store, typename ValueType, size_t Dim, size_t... Dims>
class View {
 public:
  using Getter = ValueGetter<Store, ValueType, Dim, Dims...>;

  View(Store store, size_t index) : store_(store), index_(index) {}

  typename Getter::ItemType operator[](size_t i) {
    size_t index = index_ * Dim + i;
    return Getter::value(store_, index);
  }

 private:
  Store store_;
  size_t index_;
};

template <typename Store, typename ValueType, size_t Dim, size_t... Dims>
auto ValueGetter<Store, ValueType, Dim, Dims...>::value(Store values,
                                                        size_t index) {
  return View<Store, ValueType, Dims...>(values, index);
}

template <size_t I, size_t... Dims, size_t Dim>
void AbsIndexToArray(size_t index, std::array<size_t, Dim>* array) {
  (*array)[I] = index % Dim;
  AbsIndexToArray<I - 1, Dims...>(index / Dim, array);
}

template <typename Store, typename V, size_t D1, size_t D2>
class TransposedView {
 public:
  TransposedView(Store store) : store_(std::move(store)) {}

  V& item(size_t index) {
    size_t d1 = index / D2;
    size_t d2 = index % D2;
    return store_.item(d2 * D1 + d1);
  }

 private:
  Store store_;
};

}  // namespace

template <typename V, size_t... Dims>
std::vector<V> Init(
    const std::function<V(const std::array<size_t, sizeof...(Dims)>&)>&
        provider) {
  std::vector<V> data;
  for (size_t i = 0; i < (Dims * ...); ++i) {
    std::array<size_t, sizeof...(Dims)> index = FromAbsolute<Dims...>(i);
    data.push_back(provider(index));
  }
  return data;
}

template <typename Store>
class StorePointer {
 public:
  StorePointer(Store* store) : store_(store) {}

  auto item(size_t value) -> decltype(std::declval<Store>().item(value)) {
    return store_->item(value);
  }

 private:
  Store* store_;
};

template <typename T, size_t... Dims>
class ValueHolder {
 public:
  using Getter = ValueGetter<StorePointer<ValueHolder>, T, Dims...>;
  using ValueType = T;

  ValueHolder() : data_((Dims * ...)) {}

  ValueHolder(const typename Initter<T, Dims...>::InitList& values)
      : data_((Dims * ...)) {
    Initter<T, Dims...>::Init(data_, 0, values);
  }

  explicit ValueHolder(
      const std::function<T(const std::array<size_t, sizeof...(Dims)>&)>&
          provider)
      : data_(Init<T, Dims...>(provider)) {
    DCHECK_EQ(data_.size(), (Dims * ...));
  }

  typename Getter::ItemType operator[](size_t i) {
    return Getter::value(this, {i});
  }

  T& item(size_t index) {
    DCHECK_LT(index, data_.size());
    DCHECK_GE(index, 0);
    return data_[index];
  }

 private:
  std::vector<T> data_;
};

template <typename V, size_t... Dims>
using Provider = std::function<V(const std::array<size_t, sizeof...(Dims)>&)>;

template <typename V, size_t... Dims>
using Tensor = View<ValueHolder<V, Dims...>, V, Dims...>;

template <typename V, size_t... Dims>
Tensor<V, Dims...> MakeTensor(const Provider<V, Dims...>& provider) {
  using Store = ValueHolder<V, Dims...>;
  return View<Store, V, Dims...>(Store(provider), 0);
}

template <typename V, size_t Dim1, size_t Dim2>
auto Transpose2d(ValueHolder<V, Dim1, Dim2>& value) {
  using TV =
      TransposedView<StorePointer<ValueHolder<V, Dim1, Dim2>>, V, Dim2, Dim1>;
  return internal::View<TV, V, Dim2, Dim1>(TV(&value), 0);
}

}  // namespace uchen::internal

#endif  // UCHEN_VALUE_HOLDER_H_