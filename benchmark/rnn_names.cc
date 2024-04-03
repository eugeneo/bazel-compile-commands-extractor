#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <valarray>
#include <vector>

#include <benchmark/benchmark.h>

#include "absl/log/check.h"
#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/status/status.h"

#include "uchen/core.h"
#include "uchen/layers.h"
#include "uchen/training/brainsurgeon/training_printer.h"
#include "uchen/training/grad.h"
#include "uchen/training/rnn.h"

constexpr int kNames = 100;

std::vector<std::string> names;

std::vector<std::string> ReadNames(auto path) {
  std::vector<std::string> nm;
  int boys = 0, girls = 0;
  std::filesystem::path names_csv =
      std::filesystem::current_path() / "benchmark/NationalNames.csv";
  std::ifstream file(names_csv);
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

class Input {
 public:
  using value_type = uchen::Vector<float, 'z' - 'a' + 4>;

  class Iterator {
   public:
    using iterator_category = std::input_iterator_tag;
    using value_type = typename Input::value_type;
    using difference_type = std::ptrdiff_t;
    using pointer = value_type*;
    using reference = value_type&;

    explicit Iterator(std::string_view data, size_t ind)
        : data_(data), ind_(ind) {}

    Iterator& operator++() {
      ++ind_;
      return *this;
    }

    Iterator operator++(int) {
      Iterator tmp = *this;
      ++(*this);
      return tmp;
    }

    bool operator==(const Iterator& other) const { return ind_ == other.ind_; }

    bool operator!=(const Iterator& other) const { return !(*this == other); }

    value_type operator*() const {
      if (ind_ == 0) {
        return value_type::OneHot(0);
      }
      if (ind_ == data_.length() + 1) {
        return value_type::OneHot(1);
      }
      char c = std::tolower(data_[ind_]);
      if (c >= 'a' && c <= 'z') {
        return value_type::OneHot(c - 'a' + 3);
      }
      return value_type::OneHot(2);
    }

   private:
    std::string_view data_;
    size_t ind_;
  };

  Input(std::string_view name) : name_(name) {}
  Iterator begin() const { return Iterator(name_, 0); }
  Iterator end() const { return Iterator(name_, name_.length()); }
  std::string_view str() const { return name_; }

 private:
  std::string_view name_;
};

namespace std {

std::ostream& operator<<(std::ostream& os, Input /* input */) {
  os << "(Input)";
  return os;
}

}  // namespace std

template <typename T, T... V>
constexpr std::array<T, sizeof...(V)> MakeArray(
    std::integer_sequence<T, V...> /* seq */) {
  return std::array<T, sizeof...(V)>({(V + 'a')...});
}

template <typename Model>
void CheckParameters(const uchen::ModelParameters<Model>& parameters) {
  size_t nans = 0;
  size_t infs = 0;
  size_t zeroes = 0;
  for (float p : parameters) {
    if (std::isnan(p)) {
      ++nans;
    } else if (std::isinf(p)) {
      ++infs;
    } else if (p == 0) {
      ++zeroes;
    }
  }
  std::cout << "NaNs: " << nans << ", infs: " << infs << ", zeroes: " << zeroes
            << "\n";
}

void CheckGradients(const std::valarray<float>& gradiends) {
  std::cout << gradiends.size() << " values:\n";
  bool first = true;
  for (size_t i = 0; i < std::min(gradiends.size(), static_cast<size_t>(100));
       ++i) {
    if (!first) {
      std::cout << ", ";
    }
    std::cout << gradiends[i];
    first = false;
  }
  std::cout << "\n";
}

static void BM_RnnNames(benchmark::State& state) {
  constexpr uchen::Model m =
      uchen::layers::Rnn<Input, 50>(
          uchen::layers::Linear<10> | uchen::layers::Relu |
          uchen::layers::Linear<10> | uchen::layers::Relu) |
      uchen::layers::Categories(
          MakeArray(std::make_integer_sequence<char, 'z' - 'a' + 2>()));
  std::vector<std::pair<const Input, const char>> training;
  for (std::string_view name : names) {
    for (size_t i = 1; i < name.length(); ++i) {
      char c = std::tolower(name[i]);
      DCHECK_GE(c, 'a');
      DCHECK_LE(c, 'z');
      training.emplace_back(Input(name.substr(0, i)), c);
    }
    training.emplace_back(Input(name), 'z' + 1);
  }
  size_t split = training.size() * .8;
  uchen::ModelParameters parameters = uchen::RandomParameters(&m, -1, 1, 5);
  uchen::training::brainsurgeon::RootInterceptor interceptor("rnn");
  uchen::training::GradientDescent gd(&m, std::span(training).subspan(0, 1),
                                      std::span(training).subspan(split),
                                      training.size(), &interceptor);
  gd.set_parameters(parameters);
  for (auto _ : state) {
    gd.Step(0.001, CheckGradients);
    CheckParameters(gd.parameters());
    absl::Status status = interceptor.status();
    if (!status.ok()) {
      LOG(FATAL) << status.message();
    }
    std::cout << "\n";
  }
}

BENCHMARK(BM_RnnNames);

int main(int argc, char** argv) {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  names = ReadNames(std::filesystem::current_path() /
                    "benchmark/NationalNames.csv");
  ::benchmark::Initialize(&argc, argv);
  ::benchmark::RunSpecifiedBenchmarks();
}