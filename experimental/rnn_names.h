#ifndef EXPERIMENTAL_RNN_NAMES_H
#define EXPERIMENTAL_RNN_NAMES_H

#include <filesystem>
#include <string>
#include <valarray>
#include <vector>

#include "uchen/layers.h"
#include "uchen/model.h"

namespace uchen::experimental {

namespace internal {

template <typename V, size_t S>
Vector<V, S> OneHot(size_t bit) {
  std::valarray<V> data(V{0}, S);
  data[bit] = 1;
  return Vector<V, S>(data);
}

class Input {
 public:
  using value_type = uchen::Vector<float, 'z' - 'a' + 4>;

  class Iterator {
   public:
    using iterator_category = std::input_iterator_tag;
    using value_type = typename Input::value_type;
    using difference_type = std::ptrdiff_t;
    using pointer = value_type*;
    using reference = value_type&;

    explicit Iterator(std::string_view data, size_t ind)
        : data_(data), ind_(ind) {}

    Iterator& operator++() {
      ++ind_;
      return *this;
    }

    Iterator operator++(int) {
      Iterator tmp = *this;
      ++(*this);
      return tmp;
    }

    bool operator==(const Iterator& other) const { return ind_ == other.ind_; }

    bool operator!=(const Iterator& other) const { return !(*this == other); }

    value_type operator*() const {
      if (ind_ == 0) {
        return OneHot<float, value_type::elements>(0);
      }
      if (ind_ == data_.length() + 1) {
        return OneHot<float, value_type::elements>(1);
      }
      char c = std::tolower(data_[ind_]);
      if (c >= 'a' && c <= 'z') {
        return OneHot<float, value_type::elements>(c - 'a' + 3);
      }
      return OneHot<float, value_type::elements>(2);
    }

   private:
    std::string_view data_;
    size_t ind_;
  };

  Input(std::string_view name) : name_(name) {}
  Iterator begin() const { return Iterator(name_, 0); }
  Iterator end() const { return Iterator(name_, name_.length()); }
  std::string_view str() const { return name_; }

 private:
  std::string_view name_;
};

template <typename T, T... V>
constexpr std::array<T, sizeof...(V)> MakeArray(
    std::integer_sequence<T, V...> /* seq */) {
  return std::array<T, sizeof...(V)>({(V + 'a')...});
}

}  // namespace internal

constexpr uchen::Model kNameRnn =
    uchen::layers::Rnn<internal::Input, 50>(
        uchen::layers::Linear<10> | uchen::layers::Relu |
        uchen::layers::Linear<10> | uchen::layers::Relu) |
    uchen::layers::Categories(
        internal::MakeArray(std::make_integer_sequence<char, 'z' - 'a' + 2>()));

std::vector<std::pair<const internal::Input, const char>>
PrepareTrainingDataSet(std::span<const std::string> names);

}  // namespace uchen::experimental

namespace std {

std::ostream& operator<<(std::ostream& os,
                         uchen::experimental::internal::Input /* input */);

}  // namespace std

#endif  // EXPERIMENTAL_RNN_NAMES_H