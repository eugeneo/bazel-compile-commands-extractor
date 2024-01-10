#include <array>
#include <cstddef>
#include <memory>
#include <string_view>
#include <tuple>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"

#include "uchen/core.h"
#include "uchen/input/text.h"
#include "uchen/model.h"

namespace uchen::input {

namespace layers {

template <size_t Tokens, typename EmbeddingsProvider>
class CharacterClassesDesc {
 public:
  constexpr CharacterClassesDesc() = default;

  template <typename Layer>
  constexpr Embedder<Tokens, EmbeddingsProvider> stack(
      const Layer& /* layer */) const {
    return {};
  }
};

template <size_t Tokens, typename EmbeddingsProvider>
constexpr Layer<CharacterClassesDesc<Tokens, EmbeddingsProvider>>
    CharacterClasses;
}  // namespace layers

namespace {

template <typename V, size_t TokenLen>
class SourceFileChars {
 public:
  static constexpr size_t Classes = 100;
  using Embedding = Vector<V, Classes * TokenLen>;

  Embedding Embed(std::string_view token) {
    Embedding result;
    for (size_t i = 0; i < token.size(); ++i) {
      result[i * Classes + token[i]] = 1;
    }
    return result;
  }
};

template <typename CharacterProcessor>
constexpr Model<Tokenizer<CharacterProcessor>> TextTokenizer;

TEST(TextE2ETest, AllTheWayToEmbeddings) {
  auto model = TextTokenizer<SourceFileCharacters> |
               layers::CharacterClasses<1, SourceFileChars<_Float16, 5>>;
}

}  // namespace
}  // namespace uchen::input

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}