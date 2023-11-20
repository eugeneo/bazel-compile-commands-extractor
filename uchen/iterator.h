#ifndef UCHEN_ITERATOR_H_
#define UCHEN_ITERATOR_H_

#include <cstddef>
#include <iterator>
#include <type_traits>
#include <utility>

#include "absl/log/log.h"

namespace uchen::internal {

template <typename View>
class Iterator;

template <typename View, typename Subclass>
class IteratorBase {
 public:
  explicit IteratorBase(typename View::Ind index) : index_(index) {}

  auto& operator++() {
    ++index_;
    return *reinterpret_cast<Subclass*>(this);
  }

  auto operator++(int) {
    Subclass tmp = *reinterpret_cast<Subclass*>(this);
    ++index_;
    return tmp;
  }

  auto& operator--() {
    --index_;
    return *reinterpret_cast<Subclass*>(this);
  }

  auto operator--(int) {
    Subclass tmp = *reinterpret_cast<Subclass*>(this);
    --index_;
    return tmp;
  }

  template <typename S2>
  bool operator==(const IteratorBase<View, S2>& other) const {
    return *reinterpret_cast<const Subclass*>(this)->view() ==
               *reinterpret_cast<const S2&>(other).view() &&
           index_ == other.index_;
  }

  template <typename S2>
  bool operator!=(const IteratorBase<View, S2>& other) const {
    return !(*this == other);
  }

  auto& operator+=(size_t n) {
    index_ += n;
    return *reinterpret_cast<Subclass*>(this);
  }

  auto& operator-=(size_t n) {
    index_ -= n;
    return *reinterpret_cast<Subclass*>(this);
  }

  friend void PrintTo(const IteratorBase& index, std::ostream* os) {
    *os << &(*index);
  }

  typename View::Ind index() const { return index_; }

 private:
  typename View::Ind index_;
};

template <typename View>
class Iterator : public IteratorBase<View, Iterator<View>> {
 public:
  Iterator(View* view, typename View::Ind index)
      : IteratorBase<View, Iterator<View>>(index), view_(view) {}

  decltype(std::declval<typename View::Store>().item(0)) operator*() {
    return (*view_)[this->index()];
  }

  decltype(std::declval<typename View::Store>().item(0)) operator*() const {
    return (*view_)[this->index()];
  }

  View* view() const { return view_; }

 private:
  View* view_;
};

template <typename View>
class ConstIterator : public IteratorBase<View, ConstIterator<View>> {
 public:
  ConstIterator(const View* view, typename View::Ind index)
      : IteratorBase<View, ConstIterator<View>>(index), view_(view) {}

  typename std::remove_reference_t<
      decltype(std::declval<typename View::Store>().item(0))>
  operator*() const {
    return (*view_)[this->index()];
  }

  const View* view() const { return view_; }

 private:
  const View* view_;
};

template <typename View>
Iterator<View> operator+(Iterator<View> it, size_t n) {
  it += n;
  return it;
}

template <typename View>
Iterator<View> operator+(size_t n, Iterator<View> it) {
  it += n;
  return it;
}

template <typename View>
Iterator<View> operator-(Iterator<View> it, size_t n) {
  it -= n;
  return it;
}

template <typename View>
size_t operator-(Iterator<View> a, Iterator<View> b) {
  return a.index_ - b.index_;
}

template <typename Store>
struct IsStoreIterable {
  static constexpr bool value = false;
};

template <typename Store>
  requires std::is_member_function_pointer<decltype(&Store::begin)>::value &&
           std::is_member_function_pointer<decltype(&Store::end)>::value
struct IsStoreIterable<Store> {
  static constexpr bool value = true;
};

template <typename V, typename Store>
class Iterable {
 public:
  using value_type =
      std::remove_reference_t<decltype(std::declval<Store>().item(0))>;

  explicit Iterable(size_t index) : index_(index) {}

  Iterator<V> begin() { return {static_cast<V*>(this), typename V::Ind()}; }

  ConstIterator<V> begin() const {
    return {static_cast<const V*>(this), typename V::Ind()};
  }

  Iterator<V> end() {
    return {static_cast<V*>(this), typename V::Ind() + V::Length};
  }

  ConstIterator<V> end() const {
    return {static_cast<const V*>(this), typename V::Ind() + V::Length};
  }

  size_t index() const { return index_; }

 private:
  size_t index_;
};

template <typename V, typename Store>
  requires IsStoreIterable<Store>::value
class Iterable<V, Store> {
 public:
  explicit Iterable(size_t index) : index_(index) {}

  decltype(std::declval<Store>().begin(size_t())) begin() {
    return static_cast<V*>(this)->store()->begin(index_ * V::Length);
  }

  decltype(std::declval<Store>().begin(size_t())) begin() const {
    return static_cast<const V*>(this)->store()->begin(index_ * V::Length);
  }

  decltype(std::declval<Store>().end(size_t())) end() {
    return static_cast<V*>(this)->store()->end((index_ + 1) * V::Length);
  }

  decltype(std::declval<Store>().end(size_t())) end() const {
    return static_cast<const V*>(this)->store()->end((index_ + 1) * V::Length);
  }

  size_t index() const { return index_; }

 private:
  size_t index_;
};

};  // namespace uchen::internal

namespace std {
template <typename View>
struct iterator_traits<typename uchen::internal::Iterator<View>> {
  using difference_type = size_t;
  using value_type =
      std::remove_reference<decltype(declval<typename View::Store>().item(0))>;
  using pointer = value_type*;
  using reference = value_type&;
  using iterator_category = std::bidirectional_iterator_tag;
};
}  // namespace std

#endif  // UCHEN_ITERATOR_H_