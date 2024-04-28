#include <cstddef>
#include <iterator>
#include <memory>
#include <span>
#include <valarray>

#include "absl/log/check.h"
#include "absl/strings/str_format.h"

#include "uchen/utils.h"

#ifndef UCHEN_VECTOR_H
#define UCHEN_VECTOR_H

namespace uchen {

namespace internal {

template <typename V>
class Store {
 public:
  virtual ~Store() = default;
  virtual V* data() = 0;
  virtual std::unique_ptr<Store<V>> Clone() = 0;
  virtual std::unique_ptr<Store<V>> NewStore(size_t size) = 0;
};

template <typename V>
class ValarrayStore : public Store<V> {
 public:
  explicit ValarrayStore(const std::valarray<V>& array)
      : array_(std::make_shared<std::valarray<V>>(array)) {}

  explicit ValarrayStore(std::shared_ptr<std::valarray<V>> pointer)
      : array_(std::move(pointer)) {}

  V* data() override { return &(*array_)[0]; }

  std::unique_ptr<Store<V>> Clone() override {
    return std::make_unique<ValarrayStore<V>>(array_);
  }

  std::unique_ptr<Store<V>> NewStore(size_t size) override {
    return std::make_unique<ValarrayStore<V>>(std::valarray<V>(V{0}, size));
  }

 private:
  std::shared_ptr<std::valarray<V>> array_;
};

}  // namespace internal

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

  explicit Vector(const V& v) : Vector(std::valarray<V>(v, C)){};

  Vector(std::initializer_list<V> init) : Vector(std::valarray(init)) {
    DCHECK_EQ(init.size(), C);
  }

  explicit Vector(const std::valarray<V>& values)
      : Vector(std::make_unique<internal::ValarrayStore<V>>(
            std::make_shared<std::valarray<V>>(values))) {}

  explicit Vector(std::unique_ptr<internal::Store<V>> store)
      : store_(std::move(store)), span_(store_->data(), C) {}

  Vector(std::span<const V, C> span, std::unique_ptr<internal::Store<V>> store)
      : store_(std::move(store)), span_(span) {}

  Vector(const Vector& vector)
      : store_(vector.store_->Clone()), span_(vector.span_) {}

  Vector& operator=(const Vector& vector) {
    store_ = vector.store_->Clone();
    span_ = vector.span_;
    return *this;
  }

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
      result.emplace_back(span_.subspan(i * L, L).template first<L>(),
                          store_->Clone());
    }
    return result;
  }

  template <size_t D>
    requires(D >= 0 && D < C)
  std::pair<Vector<V, D>, Vector<V, C - D>> Split() const {
    return std::make_pair(
        Vector<V, D>(span_.template first<D>(), store_->Clone()),
        Vector<V, C - D>(span_.template last<C - D>(), store_->Clone()));
  }

  internal::Store<V>* store() const { return store_.get(); }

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
  Vector<V, C + C1> Join(const Vector<V, C1>& other) const {
    auto s = store()->NewStore(C + C1);
    auto* __restrict it = s->data();
    for (size_t i = 0; i < C; ++i) {
      *it++ = span_[i];
    }
    for (size_t i = 0; i < C1; ++i) {
      *it++ = other[i];
    }
    return Vector<V, C + C1>(std::move(s));
  }

  static Vector OneHot(size_t index,
                       std::unique_ptr<internal::Store<V>> store = nullptr) {
    if (store == nullptr) {
      store = std::make_unique<internal::ValarrayStore<V>>(std::valarray<V>(C));
    }
    auto* __restrict it = store->data();
    for (size_t i = 0; i < C; ++i) {
      *it++ = index == i ? 1 : 0;
    }
    return Vector(std::move(store));
  }

 private:
  std::unique_ptr<internal::Store<V>> store_;
  std::span<const V, C> span_;
};

template <size_t I, typename V, size_t C>
  requires(I < C)
constexpr const V get(const uchen::Vector<V, C>& vector) noexcept {
  return vector[I];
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
