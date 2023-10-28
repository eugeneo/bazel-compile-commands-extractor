#ifndef UCHEN_VALUE_HOLDER_H_
#define UCHEN_VALUE_HOLDER_H_

#include <array>
#include <cstddef>
#include <initializer_list>
#include <span>
#include <type_traits>

#include "absl/log/check.h"

namespace uchen::internal {
namespace {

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

template <size_t PathLen, size_t TensorDims, typename Store>
class View;

template <bool V, size_t PathLen, size_t TensorDims, typename Store>
struct ValueGetter {
  using ItemType = View<PathLen, TensorDims, Store>;
  static ItemType value(Store* values,
                        const std::array<size_t, PathLen>& index);
};

template <size_t PathLen, size_t TensorDims, typename Store>
struct ValueGetter<true, PathLen, TensorDims, Store> {
  using ItemType = typename Store::ValueType&;
  static ItemType& value(Store* store,
                         const std::array<size_t, PathLen>& index) {
    return store->item(index);
  }
};

template <size_t PathLen, size_t TensorDims, typename Store>
class View {
 public:
  using Getter =
      ValueGetter<PathLen + 1 == TensorDims, PathLen + 1, TensorDims, Store>;
  using ValueType = typename Store::ValueType;

  View(std::array<size_t, PathLen> path, Store* store)
      : path_(path), store_(store) {}

  typename Getter::ItemType operator[](size_t i) {
    std::array<size_t, PathLen + 1> new_path;
    for (size_t j = 0; j < PathLen; ++j) {
      new_path[j] = path_[j];
    }
    new_path[PathLen] = i;
    return Getter::value(store_, new_path);
  }

 private:
  std::array<size_t, PathLen> path_;
  Store* store_;
};

template <bool V, size_t PathLen, size_t TensorDims, typename Store>
View<PathLen, TensorDims, Store>
ValueGetter<V, PathLen, TensorDims, Store>::value(
    Store* values, const std::array<size_t, PathLen>& index) {
  return View<PathLen, TensorDims, Store>(index, values);
}

template <size_t... Dims>
size_t IndexToOffset(const std::array<size_t, sizeof...(Dims)>& indices) {
  static_assert(sizeof...(Dims) > 0);
  static_assert(((Dims > 0) && ...));
  size_t offset = 0;
  size_t i = -1;
  for (size_t dim : {Dims...}) {
    size_t element = indices[++i];
    DCHECK(element < dim && element >= 0);
    offset *= dim;
    offset += element;
  }
  return offset;
}

}  // namespace

template <typename T, size_t... Dims>
class ValueHolder {
 public:
  using Getter =
      ValueGetter<sizeof...(Dims) == 1, 1, sizeof...(Dims), ValueHolder>;
  using ValueType = T;

  ValueHolder() : data_((Dims * ...)) {}

  ValueHolder(const typename Initter<T, Dims...>::InitList& values)
      : data_((Dims * ...)) {
    Initter<T, Dims...>::Init(data_, 0, values);
  }

  typename Getter::ItemType operator[](size_t i) {
    return Getter::value(this, {i});
  }

  T& item(const std::array<size_t, sizeof...(Dims)>& indices) {
    return data_[IndexToOffset<Dims...>(indices)];
  }

 private:
  std::vector<T> data_;
};
}  // namespace uchen::internal

#endif  // UCHEN_VALUE_HOLDER_H_