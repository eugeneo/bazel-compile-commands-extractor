#include <array>
#include <cstddef>
#include <memory>
#include <string_view>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"

#include "uchen/core.h"
#include "uchen/input/text.h"

namespace uchen::input {
namespace {

class EmbeddingsMap : public TokenEmbedder<float, std::string_view, 2> {
 public:
  EmbeddingsMap() : embeddings_({{"a", {1, 1}}, {"c", {2, 2}}}) {}

  Vector<float, 2> Embed(const std::string_view& token) override {
    auto it = embeddings_.find(token);
    if (it != embeddings_.end()) {
      return it->second;
    } else {
      return empty();
    }
  }

  Vector<float, 2> empty() override {
    Vector<float, 2> result = {9, 9};
    return result;
  }

 private:
  std::map<std::string, Vector<float, 2>, std::less<>> embeddings_;
};

using namespace std::string_view_literals;

TEST(EmbeddingTest, Embeds) {
  Embedder<4, float, std::string_view, 2> embeds{
      std::make_unique<EmbeddingsMap>()};
  EXPECT_THAT(embeds.Embed(std::array{"a"sv, "b"sv, "c"sv}),
              ::testing::ElementsAre(1, 1, 9, 9, 2, 2, 9, 9));
}

TEST(EmbeddingTest, EmbedsEmpty) {
  Embedder<4, float, std::string_view, 2> embeds{
      std::make_unique<EmbeddingsMap>()};
  EXPECT_THAT(embeds.Embed(std::array<std::string_view, 0>{}),
              ::testing::ElementsAre(9, 9, 9, 9, 9, 9, 9, 9));
}

TEST(EmbeddingTest, EmbedsTooLong) {
  Embedder<2, float, std::string_view, 2> embeds{
      std::make_unique<EmbeddingsMap>()};
  EXPECT_THAT(
      embeds.Embed(std::array{"a"sv, "a"sv, "a"sv, "a"sv, "a"sv, "a"sv}),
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