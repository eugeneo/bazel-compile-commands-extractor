#ifndef UCHEN_INPUT_TOKENIZER_H_
#define UCHEN_INPUT_TOKENIZER_H_

#include <cctype>
#include <map>
#include <set>
#include <string_view>
#include <vector>

#include "absl/log/log.h"

namespace uchen::input {

using namespace std::string_view_literals;

enum class TokenType {
  Identifier,
  Number,
  Operator,
  Punct,
  Whitespace,
  None,
  Unknown
};

class Tokenizer {
 public:
  struct Token {
    std::string_view data;
    TokenType type;

    bool operator==(const Token& other) const {
      return data == other.data && type == other.type;
    }

    bool operator==(const std::string_view& other) const {
      return data == other;
    }
  };

  std::vector<Token> Consume(std::string_view data) const {
    std::vector<Token> tokens;
    TokenType current_type = TokenType::None;
    size_t token_start = 0;
    size_t token_length = 0;
    for (char c : data) {
      TokenType next_type = NextTokenType(current_type, c);
      if (next_type != current_type) {
        if (token_length > 0) {
          tokens.emplace_back(
              Token{data.substr(token_start, token_length), current_type});
        }
        token_start += token_length;
        token_length = 1;
        current_type = next_type;
      } else {
        token_length++;
      }
    }
    if (token_length > 0) {
      tokens.emplace_back(
          Token{data.substr(token_start, token_length), current_type});
    }
    return tokens;
  }

 private:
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
};

}  // namespace uchen::input

#endif  // UCHEN_INPUT_TOKENIZER_H_