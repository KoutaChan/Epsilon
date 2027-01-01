// 関係のバイアスの形と、関係の属性の列。
#pragma once

namespace prism {

inline constexpr int kRelationSegments = 7;
inline constexpr int kRelationEntries = 16;   // 区分ごとのコードの数
inline constexpr int kMaxAttributes = 12;     // 関係の属性の列の上限
inline constexpr int kRelationOpponents = 3;  // 安全度の列の上限

// 関係の属性の列。safety から safeties 個は、相手ごとの、その相手から見た牌の安全度。
struct RelationColumns {
  int width;
  int tile;
  int owner;
  int event;
  int riichi;
  int lastDiscard;
  int link;
  int safety;
  int safeties;
};

}  // namespace prism
