#ifndef UCHEN_ITERATOR_H_
#define UCHEN_ITERATOR_H_

#include <iterator>
#include <type_traits>
#include <utility>

namespace uchen::internal {

template <typename View>
class Iterator {
 public:
  Iterator(View* view, typename View::Ind index) : view_(view), index_(index) {}

  decltype(std::declval<typename View::Store>().item(0)) operator*() const {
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
    LOG(INFO) << (*view_ == *other.view_) << " " << (index_ == other.index_);
    return *view_ == *other.view_ && index_ == other.index_;
  }

  bool operator!=(const Iterator& other) const { return *this != other; }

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