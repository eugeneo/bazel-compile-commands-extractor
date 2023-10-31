#include <cstddef>
#include <sstream>
#include <type_traits>
#include <vector>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "uchen/value_holder.h"

namespace uchen {
namespace {

template <typename Store, typename V, size_t D1, size_t D2>
class TransposedView {
 public:
  TransposedView(Store store) : store_(std::move(store)) {}

  V& item(size_t index) {
    size_t d1 = index / D2;
    size_t d2 = index % D2;
    return store_.item(d2 * D1 + d1);
  }

 private:
  Store store_;
};

template <typename V, size_t Dim1, size_t Dim2>
auto Transpose2d(internal::ValueHolder<V, Dim1, Dim2>& value) {
  using TV = TransposedView<
      internal::StorePointer<internal::ValueHolder<V, Dim1, Dim2>>, V, Dim2,
      Dim1>;
  return internal::View<TV, V, Dim2, Dim1>(TV(&value), 0);
}

TEST(TransposeTest, TwoDimensions) {
  internal::ValueHolder<int, 2, 3> holder = {{{1, 2, 3}, {4, 5, 6}}};
  auto t = Transpose2d(holder);
  for (size_t i = 0; i < 2; i++) {
    for (size_t j = 0; j < 3; j++) {
      EXPECT_EQ(holder[i][j], t[j][i]);
    }
  }
  t[1][0] = 24;
  EXPECT_EQ(holder[0][1], 24);
}

template <size_t... Dims>
  requires(sizeof...(Dims) > 0)
std::array<size_t, sizeof...(Dims)> FromAbsolute(size_t index) {
  std::array<size_t, sizeof...(Dims)> dimensions = {Dims...};
  std::array<size_t, sizeof...(Dims)> result;
  for (size_t i = dimensions.size(); i > 0; i--) {
    result[i - 1] = index % dimensions[i - 1];
    index /= dimensions[i - 1];
  }
  return result;
}

template <size_t L>
std::string ToString(const std::array<size_t, L>& index) {
  std::ostringstream oss;
  bool first = true;
  for (size_t s : index) {
    if (first) {
      first = false;
    } else {
      oss << ", ";
    }
    oss << s;
  }
  return oss.str();
}

TEST(TransposeTest, DoIndex) {
  for (size_t ind = 0; ind < 2 * 3 * 4; ind++) {
    LOG(INFO) << ToString(FromAbsolute<2, 3, 4>(ind));
  }
  EXPECT_TRUE(false);
}

// TEST(TransposeTest, ViewOnSubview) {
//   internal::ValueHolder<int, 2, 3, 4> holder([](const auto& ind) {
//     std::ostringstream oss;
//     bool first = true;
//     for (size_t s : ind) {
//       if (first) {
//         first = false;
//       } else {
//         oss << ", ";
//       }
//       oss << s;
//     }
//     LOG(INFO) << oss.str();
//     return 42;
//   });
// }

}  // namespace
}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}