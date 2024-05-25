#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <valarray>

#include "absl/log/check.h"
#include "absl/strings/str_format.h"

#include "uchen/memory.h"
#include "uchen/parameters.h"
#include "uchen/utils.h"

#ifndef UCHEN_VECTOR_H
#define UCHEN_VECTOR_H

namespace uchen {

namespace details {

template <typename V>
struct VectorAlignOf : public std::integral_constant<size_t, alignof(V)> {};
// 32 byte align for AVX and such
template <>
struct VectorAlignOf<float> : public std::integral_constant<size_t, 32> {};

template <typename V, size_t C>
class ArrayStore : public memory::Deletable {
 public:
  explicit ArrayStore(V value) {
    for (auto& v : data_) {
      v = value;
    }
  }
  explicit ArrayStore(std::array<V, C> init) : data_(std::move(init)) {}
  explicit ArrayStore(std::span<const V, C> init) {
    std::copy(std::move_iterator(init.begin()), std::move_iterator(init.end()),
              data_.begin());
  }

  explicit ArrayStore(const std::valarray<V>& array) {
    std::copy(std::begin(array), std::end(array), data_.begin());
  }

  std::span<V, C> data() { return data_; }

 private:
  std::array<V, C> data_;
};

}  // namespace details

template <typename V, size_t C>
  requires(C > 0)  // Might need to be dropped. I just like this check.
class Vector {
 public:
  using value_type = V;
  template <size_t T>
  using repeated_t = Vector<V, C * T>;
  template <size_t T>
    requires(C % T == 0)
  using split_t = Vector<V, C / T>;
  template <size_t S>
  using with_size = Vector<V, S>;
  template <int S>
  using resize = Vector<V, C + S>;

  constexpr static size_t elements = C;

  Vector() : Vector(V{0}) {}

  explicit Vector(const V& v) : span_(static_cast<V*>(nullptr), C) {
    auto store = std::make_shared<details::ArrayStore<V, C>>(v);
    span_ = store->data();
    store_ = std::move(store);
  };

  Vector(std::initializer_list<V> init) : span_(static_cast<V*>(nullptr), C) {
    auto store = std::make_shared<details::ArrayStore<V, C>>(init);
    span_ = store->data();
    store_ = std::move(store);
  }

  explicit Vector(const std::valarray<V>& init)
      : span_(static_cast<V*>(nullptr), C) {
    auto store = std::make_shared<details::ArrayStore<V, C>>(init);
    std::copy(std::begin(init), std::end(init), store->data().begin());
    span_ = store->data();
    store_ = std::move(store);
  }

  Vector(std::span<const V, C> span, std::shared_ptr<memory::Deletable> store)
      : store_(std::move(store)), span_(span) {}

  auto begin() const { return span_.begin(); }
  auto end() const { return span_.end(); }
  constexpr size_t size() const { return C; }

  V operator[](size_t i) const { return span_[i]; }

  V* data() { return span_.data(); }
  const V* data() const { return span_.data(); }

  template <typename V1, size_t C1>
  bool operator==(const Vector<V1, C1>& other) const {
    if (C != C1) {
      return false;
    }
    for (size_t i = 0; i < C; ++i) {
      if (span_[i] != other.values_[i]) {
        return false;
      }
    }
    return true;
  }

  V sum() const {
    V result = V{0};
    for (const V& v : span_) {
      result += v;
    }
    return result;
  }

  template <size_t Count>
    requires(C % Count == 0 && Count > 0)
  std::vector<Vector<V, C / Count>> split() const {
    constexpr size_t L = C / Count;
    std::vector<Vector<V, L>> result;
    for (size_t i = 0; i < Count; ++i) {
      result.emplace_back(span_.subspan(i * L, L).template first<L>(), store_);
    }
    return result;
  }

  template <size_t D>
    requires(D >= 0 && D < C)
  std::pair<Vector<V, D>, Vector<V, C - D>> Split() const {
    return std::make_pair(
        Vector<V, D>(span_.template first<D>(), store_),
        Vector<V, C - D>(span_.template last<C - D>(), store_));
  }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const Vector& category) {
    absl::Format(&sink, "V{");
    for (size_t i = 0; i < C; ++i) {
      absl::Format(&sink, "%v", static_cast<float>(category[i]));
      if (i < C - 1) {
        absl::Format(&sink, ", ");
      }
    }
    absl::Format(&sink, "}");
  }

  size_t ArgMax() const {
    size_t result = 0;
    for (size_t i = 1; i < C; ++i) {
      if (span_[i] > span_[result]) {
        result = i;
      }
    }
    return result;
  }

  template <size_t C1>
  Vector<V, C + C1> Join(const Vector<V, C1>& other,
                         std::span<V, C + C1> buffer,
                         std::shared_ptr<memory::Deletable> s) const {
    auto* __restrict it = buffer.data();
    for (size_t i = 0; i < C; ++i) {
      *it++ = span_[i];
    }
    for (size_t i = 0; i < C1; ++i) {
      *it++ = other[i];
    }
    return Vector<V, C + C1>(buffer, std::move(s));
  }

  Vector Emancipate() const {
    auto store = std::make_shared<details::ArrayStore<V, C>>(span_);
    return Vector(store->data(), store);
  }

  static Vector OneHot(size_t index, std::span<V, C> buffer,
                       std::shared_ptr<memory::Deletable> store) {
    auto* __restrict it = buffer.data();
    for (size_t i = 0; i < C; ++i) {
      *it++ = index == i ? 1 : 0;
    }
    return Vector(buffer, std::move(store));
  }

 private:
  std::shared_ptr<memory::Deletable> store_;
  std::span<const V, C> span_;
};

template <typename V, size_t C>
static Vector<V, C> Emancipate(const Vector<V, C>& result) {
  return result.Emancipate();
}

template <size_t I, typename V, size_t C>
  requires(I < C)
constexpr const V get(const uchen::Vector<V, C>& vector) noexcept {
  return vector[I];
}

template <typename V>
struct alignas(V::elements > 4
                   ? 32
                   : alignof(std::array<typename V::value_type, V::elements>))
    ContextForVector {
  std::array<typename V::value_type, V::elements> data;
};

template <typename V, size_t PC = 0>
struct VectorOutputLayer : public LayerTraitFields<V, PC, ContextForVector<V>> {
};

template <typename V>
std::unique_ptr<memory::DeletableHandle<V>> NewVectorStore(
    memory::LayerContext<V>* ctx) {
  if (ctx != nullptr) {
    return std::make_unique<memory::NonOwningHandle<V>>(ctx->GetScratchSpace());
  } else {
    return std::make_unique<memory::DeletableHolder<V>>();
  }
}

}  // namespace uchen

namespace std {

template <typename V, size_t C>
struct tuple_size<::uchen::Vector<V, C>>
    : public std::integral_constant<size_t, C> {};

template <size_t I, typename V, size_t C>
  requires(I < C)
struct tuple_element<I, uchen::Vector<V, C>> {
  using type = V;
};

template <typename V, size_t C>
std::ostream& operator<<(std::ostream& os, const uchen::Vector<V, C>& vector) {
  os << absl::StrFormat("%v", vector);
  return os;
}

}  // namespace std

#endif  // UCHEN_VECTOR_H
