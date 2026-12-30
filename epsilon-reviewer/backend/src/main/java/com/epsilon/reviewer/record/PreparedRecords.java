package com.epsilon.reviewer.record;

import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.id.OwnerId;
import com.epsilon.reviewer.id.RecordId;
import java.time.Duration;
import java.time.Instant;
import java.time.InstantSource;
import java.util.HashMap;
import java.util.Map;

/**
 * 取り込んだ牌譜を預かる。解析に渡していない牌譜は、取りやめるか 30 分たつと捨てる。渡した牌譜は、解析が終わって {@link #release} されるまで残す。
 * 件数と大きさの上限は、両方を合わせて数える。
 */
public final class PreparedRecords {
  static final int PER_OWNER = 4;
  static final int TOTAL = 64;

  /** 元のバイト列の合計の上限（バイト）。 */
  static final long BYTES = 128L * 1024 * 1024;

  static final Duration LIFETIME = Duration.ofMinutes(30);

  private final InstantSource clock;
  private final Map<RecordId, Entry> entries = new HashMap<>();

  public PreparedRecords() {
    this(InstantSource.system());
  }

  PreparedRecords(InstantSource clock) {
    this.clock = clock;
  }

  /** @throws ReviewerException too_many_records */
  public synchronized PreparedRecord add(OwnerId owner, LoadedRecord record, byte[] source) {
    sweep();
    long owned = entries.values().stream().filter(entry -> entry.ownedBy(owner)).count();
    long bytes = entries.values().stream().mapToLong(entry -> entry.record.source().length).sum();
    if (owned >= PER_OWNER || entries.size() >= TOTAL || bytes + source.length > BYTES)
      throw new ReviewerException(ErrorCode.TOO_MANY_RECORDS);
    var prepared = new PreparedRecord(RecordId.random(), owner, record, source);
    restore(prepared);
    return prepared;
  }

  /**
   * 牌譜を解析に渡す。
   *
   * @throws ReviewerException record_expired（牌譜が無い、期限が切れた、オーナーが違う、もう渡した）
   */
  public synchronized PreparedRecord take(OwnerId owner, RecordId id) {
    sweep();
    Entry entry = entries.get(id);
    if (entry == null || !entry.waitsFor(owner))
      throw new ReviewerException(ErrorCode.RECORD_EXPIRED);
    entries.put(id, new Entry(entry.record, null));
    return entry.record;
  }

  /** 解析に渡せなかった牌譜を戻し、そこから 30 分預かる。 */
  public synchronized void restore(PreparedRecord record) {
    entries.put(record.id(), new Entry(record, clock.instant().plus(LIFETIME)));
  }

  /** 解析しないことにした牌譜を捨てる。解析に渡した牌譜とほかのオーナーの牌譜には触れない。 */
  public synchronized void discard(OwnerId owner, RecordId id) {
    entries.computeIfPresent(id, (key, entry) -> entry.waitsFor(owner) ? null : entry);
  }

  /** 解析の終わった牌譜を捨てる。 */
  public synchronized void release(PreparedRecord record) {
    entries.remove(record.id());
  }

  /** 期限の切れた牌譜を捨てる。 */
  public synchronized void sweep() {
    Instant now = clock.instant();
    entries.values().removeIf(entry -> !entry.taken() && entry.expires.isBefore(now));
  }

  /** @param expires 捨てる時刻。解析に渡した牌譜は null */
  private record Entry(PreparedRecord record, Instant expires) {
    boolean taken() {
      return expires == null;
    }

    boolean ownedBy(OwnerId owner) {
      return record.owner().equals(owner);
    }

    boolean waitsFor(OwnerId owner) {
      return !taken() && ownedBy(owner);
    }
  }
}
