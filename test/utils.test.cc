#include "uchen/utils.h"

#include <array>
#include <cstddef>
#include <iterator>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <valarray>
#include <vector>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace uchen::testing {
namespace {

TEST(UtilsTest, SplitInBatches8x7) {
  auto batches = utils::SplitInBatches(std::vector{1, 2, 3, 4, 5, 6, 7, 8}, 7);
  EXPECT_THAT(batches, ::testing::SizeIs(7));
  EXPECT_THAT(batches[0], ::testing::ElementsAre(1, 2));
  EXPECT_THAT(batches[6], ::testing::ElementsAre(8));
}

TEST(UtilsTest, SplitInBatches6x4) {
  auto batches = utils::SplitInBatches(std::vector{1, 2, 3, 4, 5, 6}, 4);
  EXPECT_THAT(batches, ::testing::SizeIs(4));
  EXPECT_THAT(batches[0], ::testing::ElementsAre(1, 2));
  EXPECT_THAT(batches[1], ::testing::ElementsAre(3, 4));
  EXPECT_THAT(batches[2], ::testing::ElementsAre(5));
  EXPECT_THAT(batches[3], ::testing::ElementsAre(6));
}

TEST(UtilsTest, SplitInBatches0x2) {
  auto batches = utils::SplitInBatches(std::vector<size_t>{}, 2);
  EXPECT_THAT(batches, ::testing::SizeIs(2));
  EXPECT_THAT(batches[0], ::testing::ElementsAre());
  EXPECT_THAT(batches[1], ::testing::ElementsAre());
}

TEST(UtilsTest, SplitInBatches1x2) {
  auto batches = utils::SplitInBatches(std::vector<size_t>{1}, 2);
  EXPECT_THAT(batches, ::testing::SizeIs(2));
  EXPECT_THAT(batches[0], ::testing::ElementsAre(1));
  EXPECT_THAT(batches[1], ::testing::ElementsAre());
}

}  // namespace

}  // namespace uchen::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}