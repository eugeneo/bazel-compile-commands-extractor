#ifndef UCHEN_TENSOR_H_
#define UCHEN_TENSOR_H_

#include <bits/iterator_concepts.h>

#include <array>
#include <climits>
#include <concepts>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/log.h"

#include "uchen/index.h"
#include "uchen/iterator.h"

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
};

template <typename Store, size_t Dim>
struct ValueGetter<Store, Dim> {
  using ItemType = decltype(std::declval<Store>().item(0));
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

constexpr size_t Mul(std::initializer_list<size_t> dims) {
  size_t result = 1;
  for (auto dim : dims) {
    result *= dim;
  }
  return result;
}

template <typename Op, typename S1, typename S2, size_t... Dims>
void UnorderedElementWise(View<S1, Dims...>& v1, const View<S2, Dims...>& v2) {
  for (auto i = v1.begin_index(); !i.is_end(); ++i) {
    Op::apply(v1[i], v2[i]);
  }
}

template <typename S1, typename S2>
struct Assign {
  template <typename T1, typename T2>
  static void apply(T1& v1, const T2& v2) {
    v1 = v2;
  }
};

template <typename S, size_t Dim, size_t... Dims>
class View {
 public:
  using Getter = ValueGetter<S, Dim, Dims...>;
  using Ind = Index<Dim, Dims...>;
  using Store = S;

  View() : store_(Mul({Dim, Dims...})), index_(0) {}

  View(size_t index, const Store& store) : store_(store), index_(index) {}
  View(size_t index, Store&& store) : store_(store), index_(index) {}

  template <typename S2>
  View(View<S2, Dim, Dims...>&& other)
      : store_(other.begin(), other.end()), index_(0) {}

  template <typename S2>
  View(View<S2, Dim, Dims...>& other)
      : store_(other.begin(), other.end()), index_(0) {
    *this = other;
  }

  ~View() = default;

  auto begin() { return DoBegin<Store>(); }

  auto end() { return DoEnd<Store>(); }

  size_t size() const { return Dim; }

  constexpr Index<Dim, Dims...> begin_index() const {
    return Index<Dim, Dims...>();
  }

  typename Getter::ItemType operator[](size_t i) {
    DCHECK_LT(i, Dim);
    return (*this)[Index<Dim>(i)];
  }

  template <size_t... IndexDims>
  std::enable_if_t<same_dims({IndexDims...}, {Dim, Dims...}),
                   decltype(std::declval<Store>().item(0))>
  operator[](const Index<IndexDims...>& index) {
    return store_.item(index_ * (IndexDims * ...) + index.absolute_index());
  }

  template <size_t... IndexDims>
  std::enable_if_t<
      same_dims({IndexDims...}, {Dim, Dims...}),
      decltype(std::declval<typename std::add_const<Store>::type>().item(0))>
  operator[](const Index<IndexDims...>& index) const {
    return store_.item(index_ * (IndexDims * ...) + index.absolute_index());
  }

  template <size_t... IndexDims>
  std::enable_if_t<
      is_prefix({IndexDims...}, {Dim, Dims...}),
      typename Subview<sizeof...(IndexDims), Store, Dim, Dims...>::type>
  operator[](const Index<IndexDims...>& index) const {
    return typename Subview<sizeof...(IndexDims), Store, Dim, Dims...>::type(
        index_ * (IndexDims * ...) + index.absolute_index(), store_);
  }

  template <typename... Args>
  static View MakeView(Args&&... args) {
    return View(0, Store(std::forward<Args>(args)...));
  }

  template <typename S2>
  View& operator=(const View<S2, Dim, Dims...>& other) {
    assign(this, other);
    return *this;
  }

  template <typename S2>
  View& operator=(View<S2, Dim, Dims...>& other) {
    assign(this, other);
    return *this;
  }

template <typename S2>
  View& operator=(View<S2, Dim, Dims...>&& other) {
    assign(this, other);
    return *this;
  }

  bool operator==(const View& other) const {
    return store_ == other.store_ && index_ == other.index_;
  }

 private:
  template <typename St>
  Iterator<View> DoBegin() {
    return Iterator(this, Ind());
  }

  template <typename St>
    requires std::is_member_function_pointer<decltype(&St::begin)>::
        value decltype(std::declval<St>().begin(size_t()))
      DoBegin() {
    return store_.begin(index_ * Dim * (Dims * ...));
  }

  template <typename St>
  Iterator<View> DoEnd() {
    size_t mul = Dim;
    if constexpr (sizeof...(Dims) > 0) {
      mul *= (Dims * ...);
    }

    return Iterator(this, Ind() + mul);
  }

  template <typename St>
    requires std::is_member_function_pointer<
        decltype(&St::begin)>::value decltype(std::declval<St>().end(size_t()))
  DoEnd() {
    return store_.end((index_ + 1) * Dim * (Dims * ...));
  }

  template <typename S2>
  static void assign(View* v, const View<S2, Dim, Dims...>& other) {
    UnorderedElementWise<Assign<Store, S2>, Store, S2, Dim, Dims...>(*v, other);
  }

  Store store_;
  size_t index_;
};

template <typename T>
class SharedVectorStore {
 public:
  SharedVectorStore(size_t size)
      : data_(std::make_shared<std::vector<T>>(size)) {}
  // template <std::output_iterator<T> Iter>
  template <typename Iter>
  SharedVectorStore(Iter begin, Iter end)
      : data_(std::make_shared<std::vector<T>>(begin, end)) {}

  explicit SharedVectorStore(std::shared_ptr<std::vector<T>>&& data)
      : data_(std::move(data)) {}

  explicit SharedVectorStore(const SharedVectorStore& other) = default;
  explicit SharedVectorStore(SharedVectorStore&& other) = default;

  typename std::vector<T>::iterator begin(size_t offset) {
    return data_->begin() + offset;
  }

  typename std::vector<T>::iterator end(size_t offset) {
    return data_->begin() + offset;
  }

  T& item(size_t index) { return (*data_)[index]; }

  T item(size_t index) const { return (*data_)[index]; }

  bool operator==(const SharedVectorStore& other) const {
    return data_.get() == other.data_.get();
  }

 private:
  std::shared_ptr<std::vector<T>> data_;
};

}  // namespace internal

template <typename V, size_t... Dims>
using Tensor = internal::View<internal::SharedVectorStore<V>, Dims...>;

template <typename V, size_t... Dims>
Tensor<V, Dims...> MakeTensor(
    const typename internal::Initter<V, Dims...>::InitList& values) {
  auto data = std::make_shared<std::vector<V>>((Dims * ...));
  internal::Initter<V, Dims...>::Init(*data, 0, values);
  return Tensor<V, Dims...>::MakeView(std::move(data));
}

}  // namespace uchen

#endif  // UCHEN_TENSOR_H_