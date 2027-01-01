// 整数の列で届く宣言を、書かれた順に読む。
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace prism {

inline void require(bool condition, const std::string& message) {
  if (!condition) throw std::invalid_argument(message);
}

class IntReader {
 public:
  // JNI の jint は 32 ビットだが、Windows では int32_t と型が異なる。
  template <class Integer>
  IntReader(const Integer* values, size_t count) : next_(reinterpret_cast<const unsigned char*>(values)), left_(count) {
    static_assert(std::is_integral_v<Integer> && sizeof(Integer) == sizeof(int32_t));
  }

  int read() { return word<int32_t>(); }

  // least 以上 most 以下の数。
  int read(int least, int most, const char* what) {
    const int value = read();
    require(value >= least && value <= most, std::string(what) + " must be between " + std::to_string(least) + " and " +
                                                 std::to_string(most) + ", got " + std::to_string(value));
    return value;
  }

  float readFloat() { return word<float>(); }

  // 全て読み終えたことを確かめる。
  void finish() const { require(left_ == 0, "the declaration has more values than the kernels read"); }

 private:
  template <class T>
  T word() {
    static_assert(sizeof(T) == sizeof(int32_t));
    require(left_ != 0, "the declaration ends early");
    T value;
    std::memcpy(&value, next_, sizeof(T));
    next_ += sizeof(T);
    --left_;
    return value;
  }

  const unsigned char* next_;
  size_t left_;
};

}  // namespace prism
