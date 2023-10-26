#include "uchen/tensor.h"

#include <cstddef>
#include <string>
#include <type_traits>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "uchen/value_holder.h"

namespace uchen {
namespace {

TEST(Tensor, Basic1D) {
  FloatTensor<3> tensor{1.f, 2.f};
  EXPECT_EQ(tensor[0], 1);
  EXPECT_EQ(tensor[1], 2);
  EXPECT_EQ(tensor[2], 0.f);
  EXPECT_EQ(tensor.size(), 3);
  EXPECT_EQ(absl::StrFormat("%v", tensor), "Tensor(3){1.0000, 2.0000, 0.0000}");
  EXPECT_EQ(tensor, FloatTensor<3>({1.f, 2.f, 0.f}));
}

TEST(Tensor, Basic3D) {
  using ExpectedTensor = FloatTensor<3, 2>;
  FloatTensor<4, 3, 2> tensor({{{1.f, 2.f}, {3.f, 4.f}}, {{5.f}, {6.f}}});
  EXPECT_EQ(tensor[0][0][1], 2.f);
  EXPECT_EQ(tensor[1], ExpectedTensor({{5.f}, {6.f, 0.f}}));
  EXPECT_EQ(absl::StrFormat("%v", tensor),
            "Tensor(4, 3, 2){"
            "{{1.0000, 2.0000}, {3.0000, 4.0000}, {0.0000, 0.0000}}, "
            "{{5.0000, 0.0000}, {6.0000, 0.0000}, {0.0000, 0.0000}}, "
            "{{0.0000, 0.0000}, {0.0000, 0.0000}, {0.0000, 0.0000}}, "
            "{{0.0000, 0.0000}, {0.0000, 0.0000}, {0.0000, 0.0000}}}");
}

TEST(Tensor, Transpose2D) {
  FloatTensor<2, 3> tensor{{1.f, 2.f, 3.f}, {4.f, 5.f, 6.f}};
  using TransposeType = FloatTensor<3, 2>;
  EXPECT_EQ(Transpose(tensor),
            TransposeType({{1.f, 4.f}, {2.f, 5.f}, {3.f, 6.f}}));
}

TEST(Tensor, Multiply2d) {
  using ResultType = FloatTensor<2, 4>;
  FloatTensor<2, 3> a{{1.f, 2.f, 3.f}, {4.f, 5.f, 6.f}};
  FloatTensor<3, 4> b{
      {5.f, 6.f, 7.f, 8.f}, {9.f, 10.f, 11.f, 12.f}, {13.f, 14.f, 15.f, 16.f}};
  EXPECT_EQ(a * b, ResultType({{62.f, 68.f, 74.f, 80.f},
                               {143.f, 158.f, 173.f, 188.f}}));
  using VectorProductType = FloatTensor<2>;
  EXPECT_EQ(a * Transpose(b)[2], VectorProductType({74.f, 173.f}));
  EXPECT_EQ(a[1] * Transpose(b)[2], 173);
}

template <size_t>
struct Value {
  static std::string value(std::span<float> values) {
    return absl::StrFormat("%f", values[0]);
  }
};

template <>
struct Value<1> {
  static float& value(std::span<float> values) { return values[0]; }
};

template <size_t... Dims>
class FloatTensor2 {
 public:
  explicit FloatTensor2() : values_((Dims * ...)) {
    static_assert(((Dims > 0) && ...), "No negative dimensions allowed.");
    for (auto& v : values_) {
      v = 5.f;
    }
  }

  auto operator[](size_t i) {
    return Value<((Dims / Dims) + ...)>::value(values_);
  }

  size_t size() const {
    for (auto s : {Dims...}) {
      return s;
    }
  }

 private:
  std::vector<float> values_;
};

TEST(Tensor, ValueHolder1d) {
  FloatTensor2<3> tensor;
  EXPECT_EQ(tensor.size(), 3);
  EXPECT_EQ(tensor[1], 0.f);
  // tensor[1] = 42.f;
  // EXPECT_EQ(tensor[0], 0.f);
  // EXPECT_EQ(tensor[1], 42.f);
  // EXPECT_EQ(tensor[2], 0.f);
  // EXPECT_EQ(tensor, FloatTensor2<3>({1.f, 2.f, 0.f}));
}

// TEST(Tensor, ValueHolder3d) {
//   Tensor2<internal::ValueHolder<float, 3, 2, 1>> tensor;
//   EXPECT_EQ(tensor[2][1][0], 0.f);
//   tensor[2][1][0] = 42.f;
//   EXPECT_EQ(tensor[2][1][0], 42);
// }

}  // namespace
}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}