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

template <typename S>
concept Store = requires(S s) {
                  { s.item(0) };
                };

template <Store Store, size_t Dim, size_t... Dims>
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
  for (Index<Dims...> index; !index.is_end(); index++) {
    Op::apply(v1[index], v2[index]);
  }
}

template <typename S1, typename S2>
struct Assign {
  template <typename T1, typename T2>
  static void apply(T1& v1, const T2& v2) {
    v1 = v2;
  }
};

template <Store S, size_t Dim, size_t... Dims>
class View : public Iterable<View<S, Dim, Dims...>, S> {
 public:
  using Getter = ValueGetter<S, Dim, Dims...>;
  using Ind = Index<Dim, Dims...>;
  using Store = S;
  using ValueType = std::remove_reference_t<typename Getter::ItemType>;

  static constexpr std::array<size_t, sizeof...(Dims) + 1> Dimensions{Dim,
                                                                      Dims...};

  static constexpr size_t Length = Mul({Dim, Dims...});

  View() : Iterable<View, S>(0), store_(Length) {}

  View(size_t index, const Store& store)
      : Iterable<View, S>(index), store_(store) {}
  View(size_t index, Store&& store) : Iterable<View, S>(index), store_(store) {}

  template <typename S2>
  View(View<S2, Dim, Dims...>&& other)
      : Iterable<View, S>(0), store_(other.begin(), other.end()) {}

  template <typename S2>
  View(View<S2, Dim, Dims...>& other)
      : Iterable<View, S>(0), store_(other.begin(), other.end()) {
    *this = other;
  }

  ~View() = default;

  size_t size() const { return Dim; }

  typename Getter::ItemType operator[](size_t i) {
    DCHECK_LT(i, Dim);
    return (*this)[Index<Dim>(i)];
  }

  typename std::remove_reference<typename Getter::ItemType>::type operator[](
      size_t i) const {
    DCHECK_LT(i, Dim);
    return (*this)[Index<Dim>(i)];
  }

  template <size_t... IndexDims>
  std::enable_if_t<same_dims({IndexDims...}, {Dim, Dims...}),
                   decltype(std::declval<Store>().item(0))>
  operator[](const Index<IndexDims...>& index) {
    return store_.item(this->index() * (IndexDims * ...) +
                       index.absolute_index());
  }

  template <size_t... IndexDims>
  std::enable_if_t<
      same_dims({IndexDims...}, {Dim, Dims...}),
      decltype(std::declval<typename std::add_const<Store>::type>().item(0))>
  operator[](const Index<IndexDims...>& index) const {
    return store_.item(this->index() * (IndexDims * ...) +
                       index.absolute_index());
  }

  template <size_t... IndexDims>
  std::enable_if_t<
      is_prefix({IndexDims...}, {Dim, Dims...}),
      typename Subview<sizeof...(IndexDims), Store, Dim, Dims...>::type>
  operator[](const Index<IndexDims...>& index) const {
    return typename Subview<sizeof...(IndexDims), Store, Dim, Dims...>::type(
        this->index() * (IndexDims * ...) + index.absolute_index(), store_);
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
    return store_ == other.store_ && this->index() == other.index();
  }

  Store* store() { return &store_; }
  const Store* store() const { return &store_; }

 private:
  template <typename S2>
  static void assign(View* v, const View<S2, Dim, Dims...>& other) {
    UnorderedElementWise<Assign<Store, S2>, Store, S2, Dim, Dims...>(*v, other);
  }

  Store store_;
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

  typename std::vector<T>::iterator begin(size_t offset) const {
    return data_->begin() + offset;
  }

  typename std::vector<T>::iterator end(size_t offset) const {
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

template <typename S2, size_t D1, size_t D2>
void PrintTo(const View<S2, D1, D2>& t, std::ostream* os) {
  *os << "{ ";
  for (size_t i = 0; i < D1; i++) {
    const auto& row = t[i];
    for (size_t j = 0; j < D2; j++) {
      if (j > 0) {
        *os << ", ";
      }
      *os << absl::StrFormat("%2.2f", row[j]);
    }
    if (i < D1 - 1) {
      *os << "\n";
    }
  }
  *os << " }";
}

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