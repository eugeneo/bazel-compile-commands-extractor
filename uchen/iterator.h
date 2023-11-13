#ifndef UCHEN_ITERATOR_H_
#define UCHEN_ITERATOR_H_

#include <cstddef>
#include <iterator>
#include <type_traits>
#include <utility>

namespace uchen::internal {

template <typename View>
class Iterator {
 public:
  Iterator(View* view, typename View::Ind index) : view_(view), index_(index) {}

  decltype(std::declval<typename View::Store>().item(0)) operator*() const {
    LOG(INFO) << index_;
    return (*view_)[index_];
  }

  Iterator operator++() {
    ++index_;
    return *this;
  }

  Iterator operator++(int) {
    Iterator tmp = *this;
    ++index_;
    return tmp;
  }

  Iterator operator--() {
    --index_;
    return *this;
  }

  Iterator operator--(int) {
    Iterator tmp = *this;
    --index_;
    return tmp;
  }

  bool operator==(const Iterator& other) const {
    return *view_ == *other.view_ && index_ == other.index_;
  }

  bool operator!=(const Iterator& other) const { return !(*this == other); }

  Iterator& operator+=(size_t n) {
    index_ += n;
    return *this;
  }

  Iterator& operator-=(size_t n) {
    index_ -= n;
    return *this;
  }

  friend void PrintTo(const Iterator& index, std::ostream* os) {
    *os << &(*index);
  }

 private:
  View* view_;
  typename View::Ind index_;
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

template <typename V>
class Iterable {
 public:
  explicit Iterable(size_t index) : index_(index) {}

  Iterator<V> begin() { return {static_cast<V*>(this), typename V::Ind()}; }

  Iterator<V> end() {
    return {static_cast<V*>(this), typename V::Ind() + V::Length};
  }

  size_t index() const { return index_; }

 private:
  size_t index_;
};

template <typename V>
  requires(std::is_member_function_pointer<decltype(&V::Store::begin)>::value &&
           std::is_member_function_pointer<decltype(&V::Store::end)>::value)
class Iterable<V> {
 public:
  explicit Iterable(size_t index) : index_(index) {}

  decltype(std::declval<typename V::Store>().begin(size_t())) begin() {
    return V::store()->begin(index_ * V::Length);
  }

  decltype(std::declval<typename V::Store>().end(size_t())) end() {
    return V::store()->end((index_ + 1) * V::Length);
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