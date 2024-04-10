#include "experimental/rnn_names.h"

#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace uchen::experimental {

namespace {

constexpr int kNames = 100;

}

std::vector<std::pair<const internal::Input, const char>>
PrepareTrainingDataSet(std::span<const std::string> names) {
  std::vector<std::pair<const internal::Input, const char>> dataset;
  for (std::string_view name : names) {
    for (size_t i = 1; i < name.length(); ++i) {
      char c = std::tolower(name[i]);
      DCHECK_GE(c, 'a');
      DCHECK_LE(c, 'z');
      dataset.emplace_back(internal::Input(name.substr(0, i)), c);
    }
    dataset.emplace_back(internal::Input(name), 'z' + 1);
  }
  return dataset;
}

std::vector<std::string> ReadNamesDb(const std::filesystem::path& path) {
  std::vector<std::string> nm;
  int boys = 0, girls = 0;
  std::ifstream file(path);
  while (nm.size() < kNames * 2) {
    std::string line;
    if (std::getline(file, line)) {
      std::string name, sex;
      std::istringstream iss(line);
      std::string token;
      int count = 0;
      while (std::getline(iss, token, ',')) {
        count++;
        if (count == 2) {
          name = token;
        } else if (count == 4) {
          sex = token;
        }
      }
      if (sex == "F" && girls < kNames) {
        girls++;
        nm.emplace_back("F" + name);
      } else if (sex == "M" && boys < kNames) {
        boys++;
        nm.emplace_back("M" + name);
      }
    }
  }
  file.close();
  std::seed_seq seed({1});
  std::mt19937 g(seed);
  std::shuffle(nm.begin(), nm.end(), g);
  return nm;
}

}  // namespace uchen::experimental

namespace std {

std::ostream& operator<<(std::ostream& os,
                         uchen::experimental::internal::Input /* input */) {
  os << "(Input)";
  return os;
}

}  // namespace std
