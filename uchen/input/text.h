#ifndef UCHEN_INPUT_TEXT_H_
#define UCHEN_INPUT_TEXT_H_

#include <cctype>
#include <map>
#include <memory>
#include <set>
#include <string_view>
#include <vector>

#include "absl/log/log.h"

#include "uchen/core.h"
#include "uchen/layers.h"

namespace uchen::input {

enum class CharacterAction { Continue, EndToken, DropToken };

class PerCharacterProcessor {
 public:
  virtual ~PerCharacterProcessor() = default;
  virtual CharacterAction operator()(char c) = 0;
};

class SourceFileCharacters : public PerCharacterProcessor {
 public:
  CharacterAction operator()(char c);

 private:
  enum class TokenType {
    Identifier,
    Number,
    Operator,
    Punct,
    Whitespace,
    None,
    Unknown
  };

  TokenType NextTokenType(TokenType type, char c) const;
  TokenType GetCharacterTokenType(char c) const;
  TokenType current_type_ = TokenType::None;
};

class BaseTokenizer {
 public:
  using input_t = std::string_view;
  using output_t = std::vector<std::string_view>;
  constexpr static size_t parameter_count = 0;

  std::vector<std::string_view> operator()(std::string_view data) const;

  virtual std::unique_ptr<PerCharacterProcessor> CreateProcessor() const = 0;
};

template <typename CharacterProcessor>
class Tokenizer : public BaseTokenizer {
 public:
  std::unique_ptr<PerCharacterProcessor> CreateProcessor() const override {
    return std::make_unique<CharacterProcessor>();
  }
};

template <size_t InputLen, typename TokenEmbedder>
  requires(InputLen > 0)
class Embedder {
 public:
  using ProviderReturn = decltype(std::declval<TokenEmbedder>().Embed(""));
  constexpr static size_t EmbeddingSize = ProviderReturn::elements;
  using input_t = std::vector<std::string_view>;
  using output_t = typename ProviderReturn::template repeated_t<InputLen>;
  constexpr static size_t parameter_count = 0;

  output_t operator()(const input_t& tokens) const {
    output_t result;
    TokenEmbedder embedder;
    size_t i;
    for (i = 0; i < InputLen && i < tokens.size(); ++i) {
      result.Assign(i * EmbeddingSize, embedder.Embed(tokens[i]));
    }
    if (i < InputLen - 1) {
      result.Assign(i++ * EmbeddingSize, embedder.end());
    }
    for (; i < InputLen; ++i) {
      result.Assign(i * EmbeddingSize, embedder.empty());
    }
    return result;
  }
};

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
constexpr Layer<CharacterClassesDesc<Tokens, EmbeddingsProvider>> TokenClasses;

}  // namespace layers

template <typename CharacterProcessor>
constexpr Model<Tokenizer<CharacterProcessor>> TextTokenizer;

}  // namespace uchen::input

#endif  // UCHEN_INPUT_TEXT_H_