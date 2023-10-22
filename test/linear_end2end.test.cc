#include <array>
#include <cstddef>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"

#include "gtest/gtest.h"

namespace uchen {
namespace {

template <size_t Dim, size_t... Dims>
struct DimensionsString {
  std::string operator()() const {
    return absl::StrFormat("%ld, %s", Dim, DimensionsString<Dims...>()());
  }
};

template <size_t Dim>
struct DimensionsString<Dim> {
  std::string operator()() const { return absl::StrFormat("%ld", Dim); }
};

template <typename V, size_t Dim, size_t... Dims>
class Tensor {
 public:
  constexpr Tensor() = default;

  constexpr Tensor(std::initializer_list<Tensor<V, Dims...>> values) {
    size_t i = 0;
    for (const Tensor<V, Dims...>& init : values) {
      values_[i++] = init;
      if (i == values_.size()) break;
    }
  }

  constexpr Tensor(Tensor<V, Dim, Dims...>&& other) = default;

  Tensor& operator=(Tensor<V, Dim, Dims...>&& other) = default;
  Tensor& operator=(const Tensor<V, Dim, Dims...>& other) = default;

  const Tensor<V, Dims...>& operator[](size_t i) const { return values_[i]; }
  Tensor<V, Dims...>& operator[](size_t i) { return values_[i]; }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const Tensor<float, Dim, Dims...>& p) {
    sink.Append(absl::StrFormat("Tensor(%s)%s",
                                DimensionsString<Dim, Dims...>()(),
                                p.ElementsString()));
  }

  std::string ElementsString() const {
    std::string result = "{";
    for (size_t i = 0; i < values_.size(); ++i) {
      if (i != 0) result += ", ";
      result += absl::StrFormat("%v", values_[i].ElementsString());
    }
    return result + "}";
  }

 private:
  std::array<Tensor<V, Dims...>, Dim> values_;
};

template <typename V, size_t Dim>
class Tensor<V, Dim> {
 public:
  constexpr Tensor() {
    for (size_t i = 0; i < Dim; ++i) {
      values_[i] = 0;
    }
  }

  constexpr Tensor(std::initializer_list<V> values) {
    size_t i = 0;
    for (const V& init : values) {
      values_[i++] = init;
      if (i == values_.size()) break;
    }
    for (; i < values_.size(); ++i) {
      values_[i] = 0;
    }
  }

  constexpr Tensor(Tensor<V, Dim>&& other) = default;

  const V& operator[](size_t i) const { return values_[i]; }
  V& operator[](size_t i) { return values_[i]; }

  Tensor& operator=(Tensor<V, Dim>&& other) = default;
  Tensor& operator=(const Tensor<V, Dim>& other) = default;

  size_t size() const { return Dim; }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const Tensor<float, Dim>& p) {
    sink.Append(absl::StrFormat("Tensor(%ld)%s", Dim, p.ElementsString()));
  }

  std::string ElementsString() const {
    std::string result = "{";
    for (size_t i = 0; i < values_.size(); ++i) {
      if (i != 0) result += ", ";
      result += absl::StrFormat("%4.4f", values_[i]);
    }
    return result + "}";
  }

 private:
  std::array<V, Dim> values_;
};

template <typename V, size_t Dim, size_t... Dims>
bool operator==(const Tensor<V, Dim, Dims...>& t1,
                const Tensor<V, Dim, Dims...>& t2) {
  for (size_t i = 0; i < Dim; ++i) {
    if (t1[i] != t2[i]) return false;
  }
  return true;
}

TEST(Tensor, Basic1D) {
  Tensor<float, 3> tensor{1.f, 2.f};
  EXPECT_EQ(tensor[0], 1);
  EXPECT_EQ(tensor[1], 2);
  EXPECT_EQ(tensor[2], 0.f);
  EXPECT_EQ(tensor.size(), 3);
  EXPECT_EQ(absl::StrFormat("%v", tensor), "Tensor(3){1.0000, 2.0000, 0.0000}");
  Tensor<float, 3> other{1.f, 2.f, 0.f};
  EXPECT_EQ(tensor, other);
}

TEST(Tensor, Basic3D) {
  Tensor<float, 4, 3, 2> tensor({{{1.f, 2.f}, {3.f, 4.f}}, {{5.f}, {6.f}}});
  EXPECT_EQ(tensor[0][0][1], 2.f);
  Tensor<float, 2> expected{6.f, 0.f};
  EXPECT_EQ(tensor[1][1], expected) << absl::StrFormat("%v", tensor[1][1]);
  EXPECT_EQ(absl::StrFormat("%v", tensor),
            "Tensor(4, 3, 2){"
            "{{1.0000, 2.0000}, {3.0000, 4.0000}, {0.0000, 0.0000}}, "
            "{{5.0000, 0.0000}, {6.0000, 0.0000}, {0.0000, 0.0000}}, "
            "{{0.0000, 0.0000}, {0.0000, 0.0000}, {0.0000, 0.0000}}, "
            "{{0.0000, 0.0000}, {0.0000, 0.0000}, {0.0000, 0.0000}}}");
}
}  // namespace
}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}