#include <array>
#include <cstddef>
#include <memory>
#include <string_view>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"

#include "uchen/core.h"
#include "uchen/input/text.h"

namespace uchen::input {
namespace {

class EmbeddingsMap {
 public:
  EmbeddingsMap() : embeddings_({{"a", {1, 1}}, {"c", {2, 2}}}) {}

  Vector<float, 2> Embed(std::string_view token) {
    auto it = embeddings_.find(token);
    if (it != embeddings_.end()) {
      return it->second;
    } else {
      return empty();
    }
  }

  Vector<float, 2> end() {
    Vector<float, 2> result = {7, 7};
    return result;
  }

  Vector<float, 2> empty() {
    Vector<float, 2> result = {9, 9};
    return result;
  }

 private:
  std::map<std::string, Vector<float, 2>, std::less<>> embeddings_;
};

using namespace std::string_view_literals;

TEST(EmbeddingTest, Embeds) {
  Embedder<4, EmbeddingsMap> embeds;
  EXPECT_THAT(embeds(std::vector{"a"sv, "b"sv, "c"sv}),
              ::testing::ElementsAre(1, 1, 9, 9, 2, 2, 9, 9));
}

TEST(EmbeddingTest, EmbedsEmpty) {
  Embedder<4, EmbeddingsMap> embeds;
  EXPECT_THAT(embeds(std::vector<std::string_view>{}),
              ::testing::ElementsAre(7, 7, 9, 9, 9, 9, 9, 9));
}

TEST(EmbeddingTest, EmbedsShort) {
  Embedder<3, EmbeddingsMap> embeds;
  EXPECT_THAT(embeds(std::vector{"a"sv}),
              ::testing::ElementsAre(1, 1, 7, 7, 9, 9));
}

TEST(EmbeddingTest, EmbedsTooLong) {
  Embedder<2, EmbeddingsMap> embeds;
  EXPECT_THAT(embeds(std::vector{"a"sv, "a"sv, "a"sv, "a"sv, "a"sv, "a"sv}),
              ::testing::ElementsAre(1, 1, 1, 1));
}

}  // namespace
}  // namespace uchen::input

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}