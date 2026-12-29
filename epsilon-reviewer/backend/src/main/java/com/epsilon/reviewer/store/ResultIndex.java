package com.epsilon.reviewer.store;

import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.id.OwnerId;
import com.epsilon.reviewer.id.ResultId;
import java.time.Instant;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/**
 * 保存した結果のインデックス。結果の id とオーナーから meta.json の中身を引く。形式が合わず読めなかった結果も覚えておき、開こうとしたときに
 * 形式のエラーを伝える。同期はしないので、{@link ResultStore} がロックを取って呼ぶ。
 */
final class ResultIndex {
  private static final Comparator<Entry> NEWEST_FIRST =
      Comparator.comparing(Entry::created)
          .reversed()
          .thenComparing(entry -> entry.meta().resultId());

  private final Map<String, Entry> byId = new HashMap<>();

  /** オーナーから、新しい順に並べた結果を引く表。 */
  private final Map<String, List<Entry>> byOwner = new HashMap<>();

  /** オーナーと id は確かめられたが、形式が合わず読めなかった結果。 */
  private final Map<String, Unreadable> unreadable = new HashMap<>();

  void add(Entry entry) {
    byId.put(entry.meta().resultId(), entry);
    List<Entry> entries = byOwner.computeIfAbsent(entry.meta().owner(), owner -> new ArrayList<>());
    int position = Collections.binarySearch(entries, entry, NEWEST_FIRST);
    entries.add(position < 0 ? -position - 1 : position, entry);
  }

  /**
   * 形式が合わず読めなかった結果を覚える。
   *
   * @param message 読めなかった理由。その結果を開こうとしたときのエラーに使う
   */
  void addUnreadable(String resultId, String owner, String message) {
    unreadable.put(resultId, new Unreadable(owner, message));
  }

  /** インデックスにある結果。無ければ empty。 */
  Optional<ResultMeta> get(String resultId) {
    return Optional.ofNullable(byId.get(resultId)).map(Entry::meta);
  }

  /** @throws ReviewerException result_not_found（結果が無い、またはオーナーが違う）、invalid_result（そのオーナーの、形式が合わず読めなかった結果） */
  ResultMeta owned(OwnerId owner, ResultId id) {
    ResultMeta meta =
        get(id.value()).orElseThrow(() -> missing(id, owner, ErrorCode.RESULT_NOT_FOUND));
    if (!meta.owner().equals(owner.value()))
      throw new ReviewerException(ErrorCode.RESULT_NOT_FOUND);
    return meta;
  }

  /** @throws ReviewerException share_not_found（結果が無い）、invalid_result（形式が合わず読めなかった結果） */
  ResultMeta shared(ResultId id) {
    return get(id.value()).orElseThrow(() -> missing(id, null, ErrorCode.SHARE_NOT_FOUND));
  }

  /** オーナーの結果を、createdAt の新しい順に返す。時刻が同じなら resultId の昇順に並べる。 */
  List<ResultMeta> history(OwnerId owner) {
    return byOwner.getOrDefault(owner.value(), List.of()).stream().map(Entry::meta).toList();
  }

  /** インデックスにある結果を外す。 */
  void remove(ResultMeta meta) {
    Entry entry = byId.remove(meta.resultId());
    List<Entry> entries = byOwner.get(meta.owner());
    entries.remove(entry);
    if (entries.isEmpty()) byOwner.remove(meta.owner());
  }

  /** @param owner 開こうとしたオーナー。共有リンクで開くなら null */
  private ReviewerException missing(ResultId id, OwnerId owner, ErrorCode absent) {
    Unreadable invalid = unreadable.get(id.value());
    if (invalid != null && (owner == null || owner.value().equals(invalid.owner())))
      return new ReviewerException(ErrorCode.INVALID_RESULT, invalid.message());
    return new ReviewerException(absent);
  }

  /** インデックスの 1 件。並べ替えには、createdAt を読んで Instant にした時刻を使う。 */
  record Entry(ResultMeta meta, Instant created) {
    /** @throws DateTimeParseException createdAt が ISO-8601 の時刻でない */
    static Entry of(ResultMeta meta) {
      return new Entry(meta, Instant.parse(meta.createdAt()));
    }
  }

  private record Unreadable(String owner, String message) {}
}
