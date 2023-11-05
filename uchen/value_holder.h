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
#include "absl/log/log.h"

#include "uchen/index.h"

namespace uchen {
namespace internal {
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
  requires(Dim > 0 && ((Dims > 0) && ...))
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
  requires(Dim > 0)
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

  View(Store&& store, size_t index) : store_(store), index_(index) {}

  View(const Store& store, size_t index) : store_(store), index_(index) {}

  size_t size() const { return Dim; }

  typename Getter::ItemType operator[](size_t i) {
    size_t index = index_ * Dim + i;
    DLOG(INFO) << "index: " << index_ << ", i: " << i;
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
  explicit TransposedView(const View<Store, V, D1, D2>& store)
      : store_(store) {}

  V& item(size_t index) {
    auto idx = Transpose2d(IndexFromAbsolute<D1, D2>(index));
    DLOG(INFO) << "index: " << index
               << ", idx: " << IndexFromAbsolute<D1, D2>(index)
               << ", transposed: " << idx;
    return store_[idx[0]][idx[1]];
  }

 private:
  View<Store, V, D1, D2> store_;
};

template <class Store>
class SharedStorePointer {
 public:
  explicit SharedStorePointer(std::shared_ptr<Store> store)
      : store_(std::move(store)) {}

  typename Store::ValueType& item(size_t index) { return store_->item(index); }

 private:
  std::shared_ptr<Store> store_;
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

template <typename T, size_t... Dims>
class ValueHolder {
 public:
  using ValueType = T;

  ValueHolder() : data_((Dims * ...)) {}

  ValueHolder(const typename Initter<T, Dims...>::InitList& values)
      : data_((Dims * ...)) {
    Initter<T, Dims...>::Init(data_, 0, values);
  }

  ValueHolder(ValueHolder&& other) : data_(std::move(other.data_)) {}

  ValueHolder(const ValueHolder& other) = delete;

  explicit ValueHolder(
      const std::function<T(const std::array<size_t, sizeof...(Dims)>&)>&
          provider)
      : data_(Init<T, Dims...>(provider)) {
    DCHECK_EQ(data_.size(), (Dims * ...));
  }

  T& item(size_t index) {
    DCHECK_LT(index, data_.size());
    DCHECK_GE(index, 0);
    return data_[index];
  }

 private:
  std::vector<T> data_;
};

}  // namespace internal

template <typename V, size_t... Dims>
using Provider = std::function<V(const std::array<size_t, sizeof...(Dims)>&)>;

template <typename V, size_t... Dims>
using Tensor = internal::View<
    internal::SharedStorePointer<internal::ValueHolder<V, Dims...>>, V,
    Dims...>;

template <typename V, size_t... Dims>
Tensor<V, Dims...> MakeTensor(const Provider<V, Dims...>& provider) {
  using Store = internal::ValueHolder<V, Dims...>;
  return internal::View<internal::SharedStorePointer<Store>, V, Dims...>(
      internal::SharedStorePointer(std::make_shared<Store>(provider)), 0);
}

template <typename T, size_t... Dims>
Tensor<T, Dims...> MakeTensor(
    const typename internal::Initter<T, Dims...>::InitList& values) {
  using Store = internal::ValueHolder<T, Dims...>;
  return internal::View<internal::SharedStorePointer<Store>, T, Dims...>(
      internal::SharedStorePointer(std::make_shared<Store>(values)), 0);
}

template <typename Store, typename V, size_t Dim1, size_t Dim2>
auto Transpose2d(internal::View<Store, V, Dim1, Dim2>& value) {
  using TV = internal::TransposedView<Store, V, Dim1, Dim2>;
  TV transposed(value);
  return internal::View<TV, V, Dim2, Dim1>(std::move(transposed), 0);
}
}  // namespace uchen

#endif  // UCHEN_VALUE_HOLDER_H_