#include "inference/transition/board_plan.h"

#include <algorithm>
#include <numeric>

#include "inference/host_bits.h"
#include "inference/int_reader.h"
#include "inference/transition/tile_groups.h"

namespace prism::PRISM_RULE::transition {

BoardPlan::BoardPlan() {
  constexpr int tiles = kTiles;
  constexpr int groups = kTileGroups;
  static_assert(tiles <= kBlockTiles * kKindsPerTile, "the block holds every tile");
  std::vector<uint64_t> members(size_t{tiles} * groups);  // [牌, 組] → 組に入る牌
  for (int q = 0; q < tiles; ++q) {
    for (int k = 0; k < tiles; ++k) {
      for (int g = 0; g < groups; ++g) {
        if (groupsOf(q, k) >> g & 1) members[q * groups + g] |= uint64_t{1} << k;
      }
    }
  }
  // 組を、いちばん大きい集合の牌の数で分ける。
  uint32_t own[2] = {};
  uint32_t shared = 0;
  for (int g = 0; g < groups; ++g) {
    int largest = 0;
    for (int q = 0; q < tiles; ++q) largest = std::max(largest, host::bitCount(members[q * groups + g]));
    if (largest > 0) (largest > 2 ? shared : own[largest - 1]) |= 1u << g;
  }
  std::vector<uint32_t> used(tiles);
  std::vector<int> family(tiles);
  std::vector<std::vector<uint64_t>> families;  // [系列, 組] → 集合。牌の行に掛ける組は空
  for (int q = 0; q < tiles; ++q) {
    std::vector<uint64_t> sets(groups);
    for (int g = 0; g < groups; ++g) {
      const uint64_t set = members[q * groups + g];
      if (set != 0) used[q] |= 1u << g;
      if (shared >> g & 1) sets[g] = set;
    }
    family[q] = static_cast<int>(std::find(families.begin(), families.end(), sets) - families.begin());
    if (family[q] == static_cast<int>(families.size())) families.push_back(sets);
  }

  // 使う組の少ない牌から順に置く。
  const auto cost = [&](int tile) { return host::bitCount(used[tile] & ~shared); };
  std::vector<int> left(tiles);
  std::iota(left.begin(), left.end(), 0);
  std::stable_sort(left.begin(), left.end(), [&](int a, int b) { return cost(a) < cost(b); });
  std::vector<int> kinds(kBlockTiles * kKindsPerTile, -1);  // [タイル, kKindsPerTile] → 牌
  const auto place = [&](int tile, const std::vector<int>& chosen) {
    std::copy(chosen.begin(), chosen.end(), kinds.begin() + tile * kKindsPerTile);
    for (int t : chosen) left.erase(std::find(left.begin(), left.end(), t));
  };
  // 使う組がいちばん少ない牌（字牌）は、系列ごとに、前の帯の最後のタイルへ置く。
  constexpr int kLast = kBandTiles - 1;
  const int least = cost(left.front());
  int light = 0;
  for (; light < kBands - 1 && !left.empty() && cost(left.front()) == least; ++light) {
    std::vector<int> chosen;
    for (int t : left) {
      if (cost(t) == least && family[t] == family[left.front()] && chosen.size() < kKindsPerTile) chosen.push_back(t);
    }
    place(light * kBandTiles + kLast, chosen);
  }
  // 残りは帯ごとに、どの牌も使わない組が最も多くなるように選ぶ。
  for (int band = 0; band < kBands; ++band) {
    const size_t room = (band < light ? kLast : kBandTiles) * kKindsPerTile;
    std::vector<int> best;
    int fewest = groups + 1;
    for (int without = -1; without < groups; ++without) {
      std::vector<int> chosen;
      uint32_t mask = 0;
      for (int t : left) {
        if (chosen.size() == room || (without >= 0 && used[t] >> without & 1)) continue;
        chosen.push_back(t);
        mask |= used[t];
      }
      if ((without >= 0 && chosen.size() < room) || host::bitCount(mask) >= fewest) continue;
      fewest = host::bitCount(mask);
      best = chosen;
    }
    place(band * kBandTiles, best);
  }
  require(left.empty(), "the board plan does not place every tile");

  slots.assign(kBlockSlots, static_cast<uint16_t>(kBlockPositions * tiles));
  std::vector<int> first(tiles);  // 牌の、最初の局面の行
  for (int i = 0; i < kBlockTiles * kKindsPerTile; ++i) {
    if (kinds[i] < 0) continue;
    first[kinds[i]] = kFirstSlot + i * kBlockPositions;
    for (int p = 0; p < kBlockPositions; ++p) {
      slots[i * kBlockPositions + p] = static_cast<uint16_t>(p * tiles + kinds[i]);
    }
  }

  // 3 枚以上の集合の和は、大きい物から順に、受け持ちのいちばん短いウェーブへ配る。
  std::vector<uint64_t> sets;
  for (const auto& all : families) {
    for (uint64_t set : all) {
      if (set != 0 && std::find(sets.begin(), sets.end(), set) == sets.end()) sets.push_back(set);
    }
  }
  require(sets.size() * kBlockPositions <= kSums, "the board plan has too many sums");
  std::vector<int> order(sets.size() * kBlockPositions);
  std::iota(order.begin(), order.end(), 0);
  const auto size = [&](int sum) { return host::bitCount(sets[sum / kBlockPositions]); };
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return size(a) > size(b); });
  std::vector<int> owned[kBlockWaves];
  for (int sum : order) {
    const auto wave = std::min_element(steps, steps + kBlockWaves) - steps;
    owned[wave].push_back(sum);
    steps[wave] += (size(sum) + 1) / 2;
    require(steps[wave] <= kSumSteps, "a sum list of the board plan is too long");
  }
  sums.assign(size_t(kBlockWaves) * kSumSteps, 0);
  std::vector<int> sumRow(order.size());
  int row = kFirstSum;
  for (int wave = 0; wave < kBlockWaves; ++wave) {
    firstSum[wave] = row;
    uint32_t* step = &sums[wave * kSumSteps];
    for (int sum : owned[wave]) {
      sumRow[sum] = row++;
      std::vector<uint32_t> rows;
      for (int t = 0; t < tiles; ++t) {
        if (sets[sum / kBlockPositions] >> t & 1) rows.push_back((first[t] + sum % kBlockPositions) * kChannelBytes);
      }
      if (rows.size() % 2) rows.push_back(0);
      for (size_t r = 0; r < rows.size(); r += 2) {
        *step++ = rows[r] | rows[r + 1] << 16 | uint32_t{r + 2 == rows.size()};
      }
    }
  }

  reads.assign(size_t(kBlockTiles + kBands) * groups * 16, 0);
  const auto readAt = [&](int tile, int group, int kind, int position) -> uint32_t& {
    return reads[(size_t(tile) * groups + group) * 16 + kind * kBlockPositions + position];
  };
  for (int i = 0; i < kBlockTiles * kKindsPerTile; ++i) {
    for (int g = 0; g < groups && kinds[i] >= 0; ++g) {
      const uint64_t set = members[kinds[i] * groups + g];
      if (set == 0 || shared >> g & 1) continue;
      const int low = host::trailingZeros(set);
      const int high = 63 - host::leadingZeros(set);
      for (int p = 0; p < kBlockPositions; ++p) {
        const uint32_t second = low == high ? 0 : (first[high] + p) * kChannelBytes;
        readAt(i / kKindsPerTile, g, i % kKindsPerTile, p) = (first[low] + p) * kChannelBytes | second << 16;
      }
    }
  }
  for (int band = 0; band < kBands; ++band) {
    const int tile0 = band * kBandTiles;
    uint32_t mask[2] = {};  // 前の 2 つのタイル、最後のタイル
    std::vector<int> local;
    for (int i = tile0 * kKindsPerTile; i < (tile0 + kBandTiles) * kKindsPerTile; ++i) {
      if (kinds[i] < 0) continue;
      const int tile = i / kKindsPerTile;
      mask[tile == tile0 + kLast] |= used[kinds[i]];
      const int j = static_cast<int>(std::find(local.begin(), local.end(), family[kinds[i]]) - local.begin());
      if (j == static_cast<int>(local.size())) local.push_back(family[kinds[i]]);
      for (int p = 0; p < kBlockPositions; ++p) {
        familyRows[tile] |= uint64_t(j * kBlockPositions + p) << 4 * (i % kKindsPerTile * kBlockPositions + p);
      }
    }
    require(local.size() <= kKindsPerTile, "a band of the board plan holds too many families");
    BandGroups& to = bands[band];
    for (int n = 0; n < 2; ++n) {
      to.all[n] = mask[1] & own[n];
      to.lead[n] = mask[0] & ~mask[1] & own[n];
    }
    to.shared = (mask[0] | mask[1]) & shared;
    for (size_t j = 0; j < local.size(); ++j) {
      for (int g = 0; g < groups; ++g) {
        const uint64_t set = families[local[j]][g];
        if (set == 0) continue;
        const int index = static_cast<int>(std::find(sets.begin(), sets.end(), set) - sets.begin());
        for (int p = 0; p < kBlockPositions; ++p) {
          readAt(kBlockTiles + band, g, static_cast<int>(j), p) = sumRow[index * kBlockPositions + p] * kChannelBytes;
        }
      }
    }
  }
}

BoardPlanTables::BoardPlanTables(gpu::Stream stream) {
  const BoardPlan plan;
  const auto copy = [&](const auto& values, auto& array) {
    array = std::decay_t<decltype(array)>(values.size(), "the board plan");
    PRISM_GPU(gpu::copy(array.data(), values.data(), values.size() * sizeof(values[0]), gpu::hostToDevice, stream));
    return array.data();
  };
  view_.slots = copy(plan.slots, slots_);
  view_.reads = copy(plan.reads, reads_);
  view_.sums = copy(plan.sums, sums_);
  PRISM_GPU(gpu::synchronize(stream));
  std::copy(std::begin(plan.steps), std::end(plan.steps), view_.steps);
  std::copy(std::begin(plan.firstSum), std::end(plan.firstSum), view_.firstSum);
  std::copy(std::begin(plan.bands), std::end(plan.bands), view_.bands);
  std::copy(std::begin(plan.familyRows), std::end(plan.familyRows), view_.familyRows);
}

}  // namespace prism::PRISM_RULE::transition
