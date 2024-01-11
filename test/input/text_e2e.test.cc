#include <array>
#include <cstddef>
#include <memory>
#include <string_view>
#include <tuple>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"

#include "uchen/core.h"
#include "uchen/input/text.h"
#include "uchen/model.h"

namespace uchen::input {

namespace {

template <typename V, size_t TokenLen>
class SourceFileChars {
 public:
  static constexpr size_t Classes = 100;
  using Embedding = Vector<V, Classes * TokenLen>;

  Embedding Embed(std::string_view token) {
    Embedding result;
    return result;
  }

  Embedding empty() {
    Embedding result;
    for (size_t i = 0; i < TokenLen; ++i) {
      result[i * Classes] = 1;
    }
    return result;
  }

  Embedding end() {
    Embedding result;
    result[1] = 1;
    return result;
  }

 private:
  size_t CharacterCode(int c) {
    if (c < 0 || c > 127) {
      return 2;
    }
  }
};

TEST(TextE2ETest, AllTheWayToEmbeddings) {
    auto model = TextTokenizer<SourceFileCharacters> |
                 layers::TokenClasses<5, SourceFileChars<_Float16, 5>>;
    auto embeddings = model("aaaaa bb cccccc");
    std::set<size_t> ones = {1501, 2000, 2100, 2200, 2300, 2400};
    for (size_t i = 0; i < embeddings.size(); ++i) {
      EXPECT_EQ(embeddings[i], ones.find(i) == ones.end() ? 0 : 1) << i;
    }

    for (char i = 0; i < 127; i++) {
      LOG(INFO) << "\'" << i << "\'"
                << " " << static_cast<int>(i);
    }
    ASSERT_FALSE(true);
}

}  // namespace
}  // namespace uchen::input

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}