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
class Store : public memory::Deletable {
 public:
  virtual std::span<V, C> data() = 0;
};

template <typename V, size_t C>
class ArrayStore : public Store<V, C> {
 public:
  explicit ArrayStore(V value) {
    for (auto& v : data_) {
      v = value;
    }
  }
  ArrayStore(std::initializer_list<V> init) {
    std::copy(init.begin(), init.end(), data_.begin());
  }
  explicit ArrayStore(std::array<V, C> init) : data_(std::move(init)) {}
  explicit ArrayStore(std::span<const V, C> init) {
    std::copy(std::move_iterator(init.begin()), std::move_iterator(init.end()),
              data_.begin());
  }
  explicit ArrayStore(auto begin, auto end) {
    std::copy(begin, end, data_.begin());
  }

  std::span<V, C> data() override { return data_; }

  static std::unique_ptr<Store<V, C>> NewInstance(V value = V(0)) {
    return std::make_unique<ArrayStore>(value);
  }

  static std::unique_ptr<Store<V, C>> NewInstance(std::span<const V, C> value) {
    return std::make_unique<ArrayStore>(value);
  }

 private:
  std::array<V, C> data_;
};

template <typename V, size_t C>
class NonOwningStore : public Store<V, C> {
 public:
  explicit NonOwningStore(std::span<V, C> data) : data_(data) {}
  std::span<V, C> data() override { return data_; }

 private:
  std::span<V, C> data_;
};

template <typename V, size_t C>
class StoreView : public Store<V, C> {
 public:
  StoreView(std::span<V, C> data, std::shared_ptr<memory::Deletable> ref)
      : data_(data), ref_(std::move(ref)) {}
  std::span<V, C> data() override { return data_; }

 private:
  std::span<V, C> data_;
  std::shared_ptr<memory::Deletable> ref_;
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

  explicit Vector(const V& v)
      : store_(std::make_shared<details::ArrayStore<V, C>>(v)) {}

  Vector(std::initializer_list<V> init)
      : store_(std::make_shared<details::ArrayStore<V, C>>(init)) {}

  explicit Vector(std::shared_ptr<details::Store<V, C>> store)
      : store_(std::move(store)) {}

  auto begin() const { return store_->data().begin(); }
  auto end() const { return store_->data().end(); }
  constexpr size_t size() const { return C; }

  const V& operator[](size_t i) const { return store_->data()[i]; }

  const V* data() const { return store_->data().data(); }

  operator std::span<const V, C>() const { return store_->data(); }
  operator std::span<const V>() const { return store_->data(); }

  template <typename V1, size_t C1>
  bool operator==(const Vector<V1, C1>& other) const {
    if (C != C1) {
      return false;
    }
    for (size_t i = 0; i < C; ++i) {
      if ((*this)[i] != other.values_[i]) {
        return false;
      }
    }
    return true;
  }

  bool operator==(const V& v) const { return C == 1 && (*this)[0] == v; }

  V sum() const {
    V result = V{0};
    for (const V& v : store_.data()) {
      result += v;
    }
    return result;
  }

  template <size_t Count>
    requires(C % Count == 0 && Count > 0)
  std::vector<Vector<V, C / Count>> split() const {
    constexpr size_t L = C / Count;
    std::vector<Vector<V, L>> result;
    std::span d = store_->data();
    for (size_t i = 0; i < Count; ++i) {
      result.emplace_back(std::make_shared<details::StoreView<V, L>>(
          d.subspan(i * L, L).template first<L>(), store_));
    }
    return result;
  }

  template <size_t D>
    requires(D >= 0 && D < C)
  std::pair<Vector<V, D>, Vector<V, C - D>> Split() const {
    return std::make_pair(
        Vector<V, D>(data().template first<D>(), store_),
        Vector<V, C - D>(data().template last<C - D>(), store_));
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
    std::span d = store_->data();
    for (size_t i = 1; i < C; ++i) {
      if (d[i] > d[result]) {
        result = i;
      }
    }
    return result;
  }

  template <size_t C1>
  Vector<V, C + C1> Join(const Vector<V, C1>& other,
                         std::shared_ptr<details::Store<V, C + C1>> s) const {
    auto* __restrict it = s->data().data();
    std::copy(begin(), end(), it);
    std::copy(other.begin(), other.end(), it + C);
    return Vector<V, C + C1>(std::move(s));
  }

  Vector Emancipate() const {
    return Vector(std::make_shared<details::ArrayStore<V, C>>(store_->data()));
  }

  static Vector OneHot(size_t index,
                       std::shared_ptr<details::Store<V, C>> store) {
    std::span data = store->data();
    for (size_t i = 0; i < C; ++i) {
      data[i] = index == i ? 1 : 0;
    }
    return Vector(std::move(store));
  }

 private:
  std::shared_ptr<details::Store<V, C>> store_;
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

template <typename V, size_t C>
std::unique_ptr<details::Store<V, C>> NewVectorStore(
    memory::LayerContext<ContextForVector<Vector<V, C>>>* ctx) {
  if (ctx != nullptr) {
    return std::make_unique<details::NonOwningStore<V, C>>(
        ctx->GetScratchArea()->data);
  } else {
    return std::make_unique<details::ArrayStore<V, C>>(0);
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
