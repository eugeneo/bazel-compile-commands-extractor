#ifndef UCHEN_INPUT_TEXT_H_
#define UCHEN_INPUT_TEXT_H_

#include <cctype>
#include <map>
#include <set>
#include <string_view>
#include <vector>

#include "absl/log/log.h"

#include "uchen/core.h"

namespace uchen::input {

using namespace std::string_view_literals;

enum class CharacterAction { Continue, EndToken, DropToken };

class CharacterProcessor {
 public:
  virtual ~CharacterProcessor() = default;
  virtual CharacterAction Process(char c) = 0;
};

class SourceFileCharacters : public CharacterProcessor {
 public:
  CharacterAction Process(char c) override {
    TokenType next = GetCharacterTokenType(c);
    if (next == current_type_) {
      return CharacterAction::Continue;
    }
    CharacterAction action = current_type_ == TokenType::Whitespace
                                 ? CharacterAction::DropToken
                                 : CharacterAction::EndToken;
    current_type_ = next;
    return action;
  }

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

  TokenType NextTokenType(TokenType type, char c) const {
    TokenType next_type = GetCharacterTokenType(c);
    if (next_type == TokenType::None) {
      return type;
    }
    switch (type) {
      case TokenType::Identifier:
        if (next_type == TokenType::Number) {
          return TokenType::Identifier;
        }
        break;
      case TokenType::Number:
        if (".e"sv.find(c) != std::string_view::npos) {
          return TokenType::Number;
        }
        break;
      case TokenType::Operator:
      case TokenType::Punct:
      case TokenType::Whitespace:
      case TokenType::None:
      case TokenType::Unknown:
        break;
    }
    return next_type;
  }

  static TokenType GetCharacterTokenType(char c) {
    if (std::isalpha(c) || "_"sv.find(c) != std::string_view::npos) {
      return TokenType::Identifier;
    }
    if (std::isdigit(c)) {
      return TokenType::Number;
    }
    if (std::isspace(c)) {
      return TokenType::Whitespace;
    }
    if ("!+-*/%&|^~<>=&"sv.find(c) != std::string_view::npos) {
      return TokenType::Operator;
    }
    if (".,;:?()[]{}#\"$'@\\"sv.find(c) != std::string_view::npos) {
      return TokenType::Punct;
    }
    LOG(FATAL) << "Unknown character: " << c;
    return TokenType::Unknown;
  }

  TokenType current_type_ = TokenType::None;
};

// Currently this is a simple tokenizer for the source code. Will need to be
// extended to support more file formats.
class Tokenizer {
 public:
  explicit Tokenizer(std::unique_ptr<CharacterProcessor> processor)
      : processor_(std::move(processor)) {}

  std::vector<std::string_view> Consume(std::string_view data) const {
    std::vector<std::string_view> tokens;
    size_t token_start = 0;
    size_t token_length = 0;
    for (char c : data) {
      switch (processor_->Process(c)) {
        case CharacterAction::Continue:
          token_length++;
          break;
        case CharacterAction::EndToken:
          if (token_length > 0) {
            tokens.emplace_back(data.substr(token_start, token_length));
          }
          // Fallthrough.
        case CharacterAction::DropToken:
          token_start += token_length;
          token_length = 1;
          break;
      }
    }
    if (token_length > 0) {
      tokens.emplace_back(data.substr(token_start, token_length));
    }
    return tokens;
  }

 private:
  std::unique_ptr<CharacterProcessor> processor_;
};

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
class Embedder {
 public:
  explicit Embedder(
      std::unique_ptr<TokenEmbedder<V, Token, EmbeddingSize>> token_embedder)
      : token_embedder_(std::move(token_embedder)) {}

  Vector<V, TokenCount * EmbeddingSize> Embed(auto tokens) const {
    Vector<V, TokenCount * EmbeddingSize> result;
    for (size_t i = 0; i < TokenCount && i < tokens.size(); ++i) {
      result.Assign(i * EmbeddingSize, token_embedder_->Embed(tokens[i]));
    }
    for (size_t i = tokens.size(); i < TokenCount; ++i) {
      result.Assign(i * EmbeddingSize, token_embedder_->empty());
    }
    return result;
  }

 private:
  std::unique_ptr<TokenEmbedder<V, Token, EmbeddingSize>> token_embedder_;
};

}  // namespace uchen::input

#endif  // UCHEN_INPUT_TEXT_H_