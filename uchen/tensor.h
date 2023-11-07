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

template <typename Store, size_t Dim, size_t... Dims>
class View;

template <typename Store, size_t Dim, size_t... Dims>
struct ValueGetter {
  using ItemType = View<Store, Dims...>;
  static auto value(Store& values, size_t index);
};

template <typename Store, size_t Dim>
struct ValueGetter<Store, Dim> {
  using ItemType = decltype(((Store*)nullptr)->item(0));
  static ItemType value(Store& store, size_t index) {
    return store.item(index);
  }
};

template <size_t Depth, typename Store, size_t Dim, size_t... Dims>
  requires(Depth <= sizeof...(Dims))
struct Subview {
  using type = typename Subview<Depth - 1, Store, Dims...>::type;
};

template <typename Store, size_t Dim, size_t... Dims>
struct Subview<0, Store, Dim, Dims...> {
  using type = View<Store, Dim, Dims...>;
};

constexpr bool same_dims(std::initializer_list<size_t> prefix,
                         std::initializer_list<size_t> dimensions) {
  if (prefix.size() != dimensions.size()) return false;
  for (auto it1 = prefix.begin(), it2 = dimensions.begin(); it1 != prefix.end();
       ++it1, ++it2) {
    if (*it1 != *it2) return false;
  }
  return true;
}

constexpr bool is_prefix(std::initializer_list<size_t> prefix,
                         std::initializer_list<size_t> dimensions) {
  if (prefix.size() >= dimensions.size()) return false;
  for (auto it1 = prefix.begin(), it2 = dimensions.begin(); it1 != prefix.end();
       ++it1, ++it2) {
    if (*it1 != *it2) return false;
  }
  return true;
}

template <typename Store, size_t Dim, size_t... Dims>
class View {
 public:
  using Getter = ValueGetter<Store, Dim, Dims...>;

  // template <typename... Args>
  // explicit View(Args&&... args)
  //     : store_(std::forward<Args>(args)...), index_(0) {}

  View(size_t index, const Store& store) : store_(store), index_(index) {}
  View(size_t index, Store&& store) : store_(store), index_(index) {}

  size_t size() const { return Dim; }

  typename Getter::ItemType operator[](size_t i) {
    DCHECK_LT(i, Dim);
    return Getter::value(store_,
                         Index<SIZE_MAX, Dim>(index_, i).absolute_index());
  }

  template <size_t... IndexDims>
  std::enable_if_t<same_dims({IndexDims...}, {Dim, Dims...}),
                   decltype(((Store*)nullptr)->item(0))>
  operator[](const Index<IndexDims...>& index) {
    return store_.item(index_ * (IndexDims * ...) + index.absolute_index());
  }

  template <size_t... IndexDims>
  std::enable_if_t<
      is_prefix({IndexDims...}, {Dim, Dims...}),
      typename Subview<sizeof...(IndexDims), Store, Dim, Dims...>::type>
  operator[](const Index<IndexDims...>& index) {
    return typename Subview<sizeof...(IndexDims), Store, Dim, Dims...>::type(
        index_ * (IndexDims * ...) + index.absolute_index(), store_);
  }

  template <typename... Args>
  static View MakeView(Args&&... args) {
    return View(0, Store(std::forward<Args>(args)...));
  }

 private:
  Store store_;
  size_t index_;
};

template <typename Store, size_t Dim, size_t... Dims>
auto ValueGetter<Store, Dim, Dims...>::value(Store& values, size_t index) {
  return View<Store, Dims...>(index, Store(values));
}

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

template <typename ValueType, size_t Dim, size_t... Dims>
class GeneratorStore {
 public:
  explicit GeneratorStore(
      std::function<ValueType(const Index<Dim, Dims...>&)> generator)
      : generator_(std::move(generator)) {}

  ValueType item(size_t index) const {
    return generator_(Index<Dim, Dims...>(index));
  }

 private:
  std::function<ValueType(const Index<Dim, Dims...>&)> generator_;
};

}  // namespace internal

template <typename V, size_t... Dims>
using Generator = std::function<V(const Index<Dims...>&)>;

template <typename V, size_t... Dims>
using Tensor = internal::View<internal::SharedVectorStore<V>, Dims...>;

template <typename V, size_t... Dims>
internal::View<internal::GeneratorStore<V, Dims...>, Dims...> MakeTensor(
    Generator<V, Dims...> provider) {
  return internal::View<internal::GeneratorStore<V, Dims...>,
                        Dims...>::MakeView(std::move(provider));
}

template <typename V, size_t... Dims>
Tensor<V, Dims...> MakeTensor(
    const typename internal::Initter<V, Dims...>::InitList& values) {
  auto data = std::make_shared<std::vector<V>>((Dims * ...));
  internal::Initter<V, Dims...>::Init(*data, 0, values);
  return Tensor<V, Dims...>::MakeView(std::move(data));
}

}  // namespace uchen

#endif  // UCHEN_VALUE_HOLDER_H_