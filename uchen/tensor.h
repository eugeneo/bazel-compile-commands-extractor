#ifndef UCHEN_VALUE_HOLDER_H_
#define UCHEN_VALUE_HOLDER_H_

#include <array>
#include <climits>
#include <concepts>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/log/log.h"

#include "uchen/index.h"

namespace uchen {
namespace internal {
namespace {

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
  static auto value(Store& values, size_t index);
};

template <typename Store, typename ValueType, size_t Dim>
struct ValueGetter<Store, ValueType, Dim> {
  using ItemType = ValueType&;
  static ItemType& value(Store& store, size_t index) {
    return store.item(index);
  }
};

template <typename Store, typename ValueType, size_t Dim, size_t... Dims>
class View {
 public:
  using Getter = ValueGetter<Store, ValueType, Dim, Dims...>;

  explicit View(Store&& store, size_t index = 0)
      : store_(store), index_(index) {}

  size_t size() const { return Dim; }

  typename Getter::ItemType operator[](size_t i) {
    DCHECK_LT(i, Dim);
    return Getter::value(store_,
                         Index<SIZE_MAX, Dim>(index_, i).absolute_index());
  }

 private:
  Store store_;
  size_t index_;
};

template <typename Store, typename ValueType, size_t Dim, size_t... Dims>
auto ValueGetter<Store, ValueType, Dim, Dims...>::value(Store& values,
                                                        size_t index) {
  return View<Store, ValueType, Dims...>(Store(values), index);
}

}  // namespace

template <typename T>
class SharedVectorStore {
 public:
  explicit SharedVectorStore(std::shared_ptr<std::vector<T>>&& data)
      : data_(std::move(data)) {}

  explicit SharedVectorStore(const SharedVectorStore& other) = default;
  explicit SharedVectorStore(SharedVectorStore&& other) = default;

  T& item(size_t index) { return (*data_)[index]; }

 private:
  std::shared_ptr<std::vector<T>> data_;
};

}  // namespace internal

template <typename V, size_t... Dims>
using Provider = std::function<V(const Index<Dims...>&)>;

template <typename V, size_t... Dims>
using Tensor = internal::View<internal::SharedVectorStore<V>, V, Dims...>;

template <typename V, size_t... Dims>
Tensor<V, Dims...> MakeTensor(const Provider<V, Dims...>& provider) {
  auto data = std::make_shared<std::vector<V>>((Dims * ...));
  for (size_t i = 0; i < (Dims * ...); ++i) {
    (*data)[i] = provider(IndexFromAbsolute<Dims...>(i));
  }
  using Store = internal::SharedVectorStore<V>;
  return internal::View<Store, V, Dims...>(Store(std::move(data)));
}

template <typename V, size_t... Dims>
Tensor<V, Dims...> MakeTensor(
    const typename internal::Initter<V, Dims...>::InitList& values) {
  auto data = std::make_shared<std::vector<V>>((Dims * ...));
  internal::Initter<V, Dims...>::Init(*data, 0, values);
  using Store = internal::SharedVectorStore<V>;
  return internal::View<Store, V, Dims...>(Store(std::move(data)));
}

}  // namespace uchen

#endif  // UCHEN_VALUE_HOLDER_H_