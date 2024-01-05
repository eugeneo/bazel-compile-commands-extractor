#include <array>
#include <cstddef>
#include <memory>
#include <string_view>

#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"

#include "gmock/gmock.h"
#include "uchen/core.h"

namespace uchen::input {
namespace {

template <concepts::Arithmetic V, typename Token, size_t EmbeddingSize>
  requires(EmbeddingSize > 0)
class TokenEmbedder {
 public:
  virtual ~TokenEmbedder() = default;
  virtual Vector<V, EmbeddingSize> Embed(const Token& token) = 0;
  virtual Vector<V, EmbeddingSize> empty() = 0;
};

template <size_t TokenCount, concepts::Arithmetic V, typename Token,
          size_t EmbeddingSize>
  requires(EmbeddingSize > 0)
class Embeddings {
 public:
  explicit Embeddings(
      std::unique_ptr<TokenEmbedder<V, Token, EmbeddingSize>> token_embedder)
      : token_embedder_(std::move(token_embedder)) {}

  Vector<V, TokenCount * EmbeddingSize> Embed(auto tokens) const {
    Vector<V, TokenCount * EmbeddingSize> result;
    return result;
  }

 private:
  std::unique_ptr<TokenEmbedder<V, Token, EmbeddingSize>> token_embedder_;
};

class EmbeddingsMap : public TokenEmbedder<float, std::string_view, 2> {
 public:
  Vector<float, 3> Embed(const std::string_view& token) override {}
  Vector<float, 3> empty() override {}
};

using namespace std::string_view_literals;

TEST(EmbeddingTest, Embedding) {
  Embeddings<3, float, std::string_view, 2> embeds{
      std::make_unique<EmbeddingsMap>()};
  EXPECT_THAT(embeds.Embed(std::array{"a"sv, "c"sv}),
              ::testing::ElementsAre(1, 1, 2, 2, 9, 9));
}

}  // namespace
}  // namespace uchen::input

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}