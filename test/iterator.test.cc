#include "uchen/iterator.h"

#include <array>
#include <cstddef>
#include <type_traits>
#include <vector>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "uchen/operations.h"
#include "uchen/tensor.h"

namespace uchen {
namespace {

class StoreWithIterator {
 public:
  StoreWithIterator(size_t /* unused */) {}

  int begin(size_t /* unused */) { return 42; }

  int end(size_t /* unused */) { return 44; }

  size_t item(size_t a) const { return a + 42; }
};

class StoreWithoutIterator {
 public:
  explicit StoreWithoutIterator(size_t /* unused */) {}

  int item(size_t /* unused */) const { return 0; }
};

TEST(IteratorTest, UsesStoreIterator) {
  static_assert(internal::IsStoreIterable<StoreWithIterator>::value);
  internal::View<StoreWithIterator, 2, 2> t;
  EXPECT_EQ(t.begin(), 42);
  EXPECT_EQ(t.end(), 44);
}

TEST(IteratorTest, DoesNotUseStoreIterator) {
  static_assert(!internal::IsStoreIterable<StoreWithoutIterator>::value);
  internal::View<StoreWithoutIterator, 2, 2> t;
  EXPECT_EQ(*t.begin(), 0);
}

TEST(IteratorTest, IteratorAssignable) {
  Tensor<float, 2> t;
  *t.begin() = 42;
  EXPECT_THAT(std::vector<float>(t.begin(), t.end()),
              testing::ElementsAre(42, 0));
}

}  // namespace
}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}