// FP16 の部品。残差・Attention の出力・正規化した行・FFN の隠れ層と、それらに掛ける重みの写しは FP16 で持つ。2 要素ずつ 1 ワードに詰め、
// 先の要素を下位に置く。
#pragma once

#include "backend/device.h"

namespace prism {

#ifndef __CUDACC__
using f16x2 = _Float16 __attribute__((ext_vector_type(2)));
#endif

namespace half {

// 最近接偶数に丸めた FP16 のビットと、その値。
#ifdef __CUDACC__
__device__ __forceinline__ uint16_t bits(float value) { return device::bits<uint16_t>(__float2half_rn(value)); }

__device__ __forceinline__ float wide(uint16_t bits) { return __half2float(device::bits<__half>(bits)); }
#else
__device__ __forceinline__ uint16_t bits(float value) { return device::bits<uint16_t>(static_cast<_Float16>(value)); }

__device__ __forceinline__ float wide(uint16_t bits) { return static_cast<float>(device::bits<_Float16>(bits)); }
#endif

// 詰めた 2 要素の、下位と上位。
__device__ __forceinline__ float lower(uint32_t pair) { return wide(static_cast<uint16_t>(pair)); }
__device__ __forceinline__ float upper(uint32_t pair) { return wide(static_cast<uint16_t>(pair >> 16)); }

// 1 ワード（2 要素）の演算。
//   pack           2 つの FP32 を FP16 に丸めて詰める
//   packDirect     pack と同じ
//   packTruncated  pack を、0 の向きの丸めで
//   twice          1 つの FP32 を FP16 に丸めて、2 要素とも同じにする
//   add・multiply  詰めた 2 要素 x と low・high の和と積を、FP16 に丸めて詰める
//   scaleAdd       low・high（か、詰めた 2 要素 x）の factor 倍と、lowOffset・highOffset の和を、FP16 に丸めて詰める
//   addLow・addHigh  詰めた 2 要素の、下位と上位の片方と x の和（FP32）
//   addPairs・multiplyPairs  詰めた 2 要素どうしの和と積
//   dot            詰めた 2 要素どうしの内積を sum に足す
//   unpack4        詰めた 2 要素の組 2 つを、FP32 の 4 要素に広げる
#ifdef __CUDACC__
__device__ __forceinline__ uint32_t pack(float low, float high) {
  return bits(low) | static_cast<uint32_t>(bits(high)) << 16;
}
__device__ __forceinline__ uint32_t packDirect(float low, float high) { return pack(low, high); }
__device__ __forceinline__ uint32_t packTruncated(float low, float high) {
  return device::bits<uint16_t>(__float2half_rz(low)) |
         static_cast<uint32_t>(device::bits<uint16_t>(__float2half_rz(high))) << 16;
}
__device__ __forceinline__ uint32_t twice(float value) { return bits(value) * 0x00010001u; }
__device__ __forceinline__ uint32_t add(uint32_t x, float low, float high) {
  return pack(roundedAdd(lower(x), low), roundedAdd(upper(x), high));
}
__device__ __forceinline__ uint32_t multiply(uint32_t x, float low, float high) {
  return pack(roundedMultiply(lower(x), low), roundedMultiply(upper(x), high));
}
__device__ __forceinline__ uint32_t scaleAdd(float low, float high, float factor, float lowOffset, float highOffset) {
  return pack(fusedMultiplyAdd(low, factor, lowOffset), fusedMultiplyAdd(high, factor, highOffset));
}
__device__ __forceinline__ uint32_t scaleAdd(uint32_t x, float factor, float lowOffset, float highOffset) {
  return scaleAdd(lower(x), upper(x), factor, lowOffset, highOffset);
}
__device__ __forceinline__ float addLow(float x, uint32_t pair) { return roundedAdd(x, lower(pair)); }
__device__ __forceinline__ float addHigh(float x, uint32_t pair) { return roundedAdd(x, upper(pair)); }
__device__ __forceinline__ uint32_t addPairs(uint32_t a, uint32_t b) { return add(a, lower(b), upper(b)); }
__device__ __forceinline__ uint32_t multiplyPairs(uint32_t a, uint32_t b) { return multiply(a, lower(b), upper(b)); }
__device__ __forceinline__ float dot(uint32_t a, uint32_t b, float sum) {
  return fusedMultiplyAdd(upper(a), upper(b), fusedMultiplyAdd(lower(a), lower(b), sum));
}
__device__ __forceinline__ f32x4 unpack4(uint32_t low, uint32_t high) {
  return f32x4{lower(low), upper(low), lower(high), upper(high)};
}
#else
__device__ __forceinline__ uint32_t pack(float low, float high) {
  return device::bits<uint32_t>(f16x2{static_cast<_Float16>(low), static_cast<_Float16>(high)});
}
__device__ __forceinline__ uint32_t packTruncated(float low, float high) {
  return device::bits<uint32_t>(__builtin_amdgcn_cvt_pkrtz(low, high));
}
__device__ __forceinline__ uint32_t twice(float value) {
  const _Float16 rounded = static_cast<_Float16>(value);
  return device::bits<uint32_t>(f16x2{rounded, rounded});
}

// packDirect・add・multiply・scaleAdd は、FP16 への丸めが 1 回の積和 2 命令。C++ の式から作ると、詰め直しの命令が 1 つ余る。FP32 の
// 被演算子に、v_rcp などの超越関数の結果をそのまま渡さないこと（コンパイラーは、読む前に要る待ちをアセンブリの前には入れない）。
__device__ __forceinline__ uint32_t packDirect(float low, float high) {
  uint32_t pair;
  asm("v_fma_mixlo_f16 %0, %1, 1.0, 0 op_sel_hi:[0,0,0]" : "=&v"(pair) : "v"(low));
  asm("v_fma_mixhi_f16 %0, %1, 1.0, 0 op_sel_hi:[0,0,0]" : "+v"(pair) : "v"(high));
  return pair;
}
__device__ __forceinline__ uint32_t add(uint32_t x, float low, float high) {
  uint32_t sum;
  asm("v_fma_mixlo_f16 %0, %1, 1.0, %2 op_sel_hi:[1,0,0]" : "=&v"(sum) : "v"(x), "v"(low));
  asm("v_fma_mixhi_f16 %0, %1, 1.0, %2 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(sum) : "v"(x), "v"(high));
  return sum;
}
__device__ __forceinline__ uint32_t multiply(uint32_t x, float low, float high) {
  uint32_t product;
  asm("v_fma_mixlo_f16 %0, %1, %2, 0 op_sel_hi:[1,0,0]" : "=&v"(product) : "v"(x), "v"(low));
  asm("v_fma_mixhi_f16 %0, %1, %2, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(product) : "v"(x), "v"(high));
  return product;
}
__device__ __forceinline__ uint32_t scaleAdd(float low, float high, float factor, float lowOffset, float highOffset) {
  uint32_t pair;
  asm("v_fma_mixlo_f16 %0, %1, %2, %3 op_sel_hi:[0,0,0]" : "=&v"(pair) : "v"(low), "v"(factor), "v"(lowOffset));
  asm("v_fma_mixhi_f16 %0, %1, %2, %3 op_sel_hi:[0,0,0]" : "+v"(pair) : "v"(high), "v"(factor), "v"(highOffset));
  return pair;
}
__device__ __forceinline__ uint32_t scaleAdd(uint32_t x, float factor, float lowOffset, float highOffset) {
  uint32_t pair;
  asm("v_fma_mixlo_f16 %0, %1, %2, %3 op_sel_hi:[1,0,0]" : "=&v"(pair) : "v"(x), "v"(factor), "v"(lowOffset));
  asm("v_fma_mixhi_f16 %0, %1, %2, %3 op_sel:[1,0,0] op_sel_hi:[1,0,0]"
      : "+v"(pair)
      : "v"(x), "v"(factor), "v"(highOffset));
  return pair;
}

__device__ __forceinline__ float addLow(float x, uint32_t pair) {
  float sum;
  asm("v_fma_mix_f32 %0, %1, 1.0, %2 op_sel_hi:[0,0,1]" : "=v"(sum) : "v"(x), "v"(pair));
  return sum;
}
__device__ __forceinline__ float addHigh(float x, uint32_t pair) {
  float sum;
  asm("v_fma_mix_f32 %0, %1, 1.0, %2 op_sel:[0,0,1] op_sel_hi:[0,0,1]" : "=v"(sum) : "v"(x), "v"(pair));
  return sum;
}

__device__ __forceinline__ uint32_t addPairs(uint32_t a, uint32_t b) {
  return device::bits<uint32_t>(device::bits<f16x2>(a) + device::bits<f16x2>(b));
}
__device__ __forceinline__ uint32_t multiplyPairs(uint32_t a, uint32_t b) {
  return device::bits<uint32_t>(device::bits<f16x2>(a) * device::bits<f16x2>(b));
}
__device__ __forceinline__ float dot(uint32_t a, uint32_t b, float sum) {
  return __builtin_amdgcn_fdot2(device::bits<f16x2>(a), device::bits<f16x2>(b), sum, false);
}
__device__ __forceinline__ f32x4 unpack4(uint32_t low, uint32_t high) {
  const f16x2 a = device::bits<f16x2>(low), b = device::bits<f16x2>(high);
  return f32x4{static_cast<float>(a[0]), static_cast<float>(a[1]), static_cast<float>(b[0]), static_cast<float>(b[1])};
}
#endif

// 8 個の FP32 を FP16 に丸めて 16 バイトに詰める。
__device__ __forceinline__ u32x4 pack8(const float (&values)[8]) {
  u32x4 packed;
#pragma unroll
  for (int w = 0; w < 4; ++w) packed[w] = pack(values[2 * w], values[2 * w + 1]);
  return packed;
}

__device__ __forceinline__ u32x4 pack8(const f32x8& values) {
  u32x4 packed;
#pragma unroll
  for (int w = 0; w < 4; ++w) packed[w] = packDirect(values[2 * w], values[2 * w + 1]);
  return packed;
}

// 詰めた 8 要素と values の和。
__device__ __forceinline__ u32x4 add8(const u32x4& x, const f32x8& values) {
  u32x4 sums;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint32_t pair = x[w];
    sums[w] = add(pair, values[2 * w], values[2 * w + 1]);
  }
  return sums;
}

// 詰めた 8 要素の factor 倍と offsets の和。
__device__ __forceinline__ u32x4 scaleAdd8(const u32x4& x, float factor, const f32x8& offsets) {
  u32x4 sums;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint32_t pair = x[w];
    sums[w] = scaleAdd(pair, factor, offsets[2 * w], offsets[2 * w + 1]);
  }
  return sums;
}

// 8 個の values·factor + offsets。
__device__ __forceinline__ u32x4 scaleAdd8(const f32x8& values, float factor, const f32x8& offsets) {
  u32x4 packed;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    packed[w] = scaleAdd(values[2 * w], values[2 * w + 1], factor, offsets[2 * w], offsets[2 * w + 1]);
  }
  return packed;
}

// 詰めた 8 要素に、2 要素の組 factors を掛ける。
__device__ __forceinline__ u32x4 scale8(u32x4 packed, uint32_t factors) {
  u32x4 scaled;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint32_t pair = packed[w];
    scaled[w] = multiplyPairs(pair, factors);
  }
  return scaled;
}

__device__ __forceinline__ u32x4 scale8(u32x4 packed, float factor) { return scale8(packed, twice(factor)); }

__device__ __forceinline__ void unpack8(u32x4 packed, float (&values)[8]) {
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint32_t pair = packed[w];
    values[2 * w] = lower(pair);
    values[2 * w + 1] = upper(pair);
  }
}

// lane ごとの 8 値から、mma のオペランドを作る。行 lane & 15 の K の 0〜7 を下の 16 lane が、8〜15 を上の 16 lane が持つこと。
__device__ __forceinline__ Fp16Fragment joinHalves(const u32x4& own) {
#ifdef __CUDACC__
  return cuda_tile::gatherFragment<Fp16Fragment>(own);
#else
  u32x4 low;
  u32x4 high;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint32_t word = own[w];
    low[w] = device::lowerHalfWord(word);
    high[w] = device::upperHalfWord(word);
  }
  return ::prism::sharedFragment<Fp16Fragment>(low, high);
#endif
}

// lane の行 lane & 15 の 16 要素（mma の A・B）。先頭は 16 バイト境界にそろうこと。共有メモリにある行は sharedFragment で読む。
__device__ __forceinline__ Fp16Fragment sharedFragment(const uint16_t* row) {
  return ::prism::sharedFragment<Fp16Fragment>(*reinterpret_cast<const u32x4*>(row),
                                               *reinterpret_cast<const u32x4*>(row + 8));
}
__device__ __forceinline__ Fp16Fragment fragment(const uint16_t* row) {
#ifdef __CUDACC__
  return joinHalves(*reinterpret_cast<const u32x4*>(row + 8 * fragmentParityOfLane(cuda_tile::tileLane())));
#else
  return sharedFragment(row);
#endif
}

// 行の並び base から読む、行列積の右のオペランド。行 lane & 15 は、先頭から row バイトの所にある。
struct RowOperands {
  const uint16_t* base;
#ifdef __CUDACC__
  FragmentPlace place;

  RowOperands() = default;
  __device__ __forceinline__ RowOperands(const uint16_t* base, uint32_t row) : base(base), place(fragmentPlace(row)) {}

  // 列 column から続く 16 要素。
  __device__ __forceinline__ Fp16Fragment at(int column) const {
    Fp16Fragment values;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int bytes = static_cast<int>(sizeof(uint16_t)) * (column + 8 * (w / 2));
      values[w] = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const char*>(base) + place.rows[w % 2] + bytes);
    }
    return values;
  }
#else
  uint32_t row;

  RowOperands() = default;
  __device__ __forceinline__ RowOperands(const uint16_t* base, uint32_t row) : base(base), row(row) {}

  __device__ __forceinline__ Fp16Fragment at(int column) const {
    return fragment(reinterpret_cast<const uint16_t*>(reinterpret_cast<const char*>(base) + row) + column);
  }
#endif
};

// オペランドの行 lane & 15 の、二乗の和。
struct RowSquares {
#ifdef __CUDACC__
  float sums[2];  // lane が持つ 2 行の分

  __device__ __forceinline__ void add(const Fp16Fragment& values) {
#pragma unroll
    for (int w = 0; w < 4; ++w) sums[w % 2] = dot(values[w], values[w], sums[w % 2]);
  }
  __device__ __forceinline__ float total() const {
    const int lane = cuda_tile::tileLane();
    float rows[2] = {sums[0], sums[1]};
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      rows[r] += exchange<1>(rows[r]);
      rows[r] += exchange<2>(rows[r]);
    }
    return readLane(rows[lane & 1], 4 * (lane & 7) + (lane >> 3 & 1));
  }
#else
  float sum;

  __device__ __forceinline__ void add(const Fp16Fragment& values) {
    using Words = unsigned int __attribute__((ext_vector_type(8)));
    const Words words = __builtin_bit_cast(Words, values);
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const uint32_t pair = words[w];
      sum = dot(pair, pair, sum);
    }
    device::computeHere(sum);
  }
  __device__ __forceinline__ float total() const { return sum; }
#endif
};

}  // namespace half

#ifdef __CUDACC__
// 要素ごとの和を FP16 に丸める。
__device__ __forceinline__ Fp16Fragment operator+(Fp16Fragment a, const Fp16Fragment& b) {
#pragma unroll
  for (int w = 0; w < 4; ++w) a[w] = half::addPairs(a[w], b[w]);
  return a;
}
#endif

}  // namespace prism
