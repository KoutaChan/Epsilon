package com.epsilon.reviewer.record;

import com.epsilon.mahjong.rules.Variant;
import com.epsilon.reviewer.TestRecords;
import com.epsilon.reviewer.TestReviewer;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.id.OwnerId;
import java.time.Instant;
import org.testng.Assert;
import org.testng.annotations.BeforeMethod;
import org.testng.annotations.Test;

/** 取り込んだ牌譜を預かる上限と期限。 */
public class PreparedRecordsTest {
  private static final OwnerId OWNER = TestReviewer.OWNER;
  private static final OwnerId OTHER = TestReviewer.OTHER;
  private static final byte[] SOURCE = TestRecords.played(Variant.TENHOU_4P, 0);
  private static final LoadedRecord RECORD = LoadedRecord.read(SOURCE);

  private Instant now;
  private PreparedRecords records;

  @BeforeMethod
  public void create() {
    now = Instant.EPOCH;
    records = new PreparedRecords(() -> now);
  }

  @Test
  public void anOwnerKeepsFourRecordsCountingTheTakenOnes() {
    PreparedRecord taken = add(OWNER);
    records.take(OWNER, taken.id());
    PreparedRecord waiting = add(OWNER);
    for (int i = 2; i < PreparedRecords.PER_OWNER; i++) add(OWNER);
    TestReviewer.refused(ErrorCode.TOO_MANY_RECORDS, () -> add(OWNER));
    add(OTHER);
    records.discard(OWNER, taken.id());
    records.discard(OTHER, waiting.id());
    TestReviewer.refused(ErrorCode.TOO_MANY_RECORDS, () -> add(OWNER));
    records.discard(OWNER, waiting.id());
    add(OWNER);
    records.release(taken);
    add(OWNER);
  }

  @Test
  public void theWholeStoreHasLimits() {
    for (int i = 0; i < PreparedRecords.TOTAL; i++)
      add(OwnerId.fromCookieKey("owner " + i / PreparedRecords.PER_OWNER));
    TestReviewer.refused(ErrorCode.TOO_MANY_RECORDS, () -> add(OWNER));
    var large = new PreparedRecords();
    large.add(OWNER, RECORD, new byte[(int) PreparedRecords.BYTES]);
    TestReviewer.refused(ErrorCode.TOO_MANY_RECORDS, () -> large.add(OTHER, RECORD, new byte[1]));
  }

  @Test
  public void aRecordIsTakenOnceByItsOwnerAndCanBeRestored() {
    PreparedRecord record = add(OWNER);
    TestReviewer.refused(ErrorCode.RECORD_EXPIRED, () -> records.take(OTHER, record.id()));
    Assert.assertSame(records.take(OWNER, record.id()), record);
    TestReviewer.refused(ErrorCode.RECORD_EXPIRED, () -> records.take(OWNER, record.id()));
    records.restore(record);
    Assert.assertSame(records.take(OWNER, record.id()), record);
  }

  @Test
  public void waitingRecordsExpireButTakenOnesStay() {
    PreparedRecord waiting = add(OWNER);
    PreparedRecord taken = add(OWNER);
    records.take(OWNER, taken.id());
    now = now.plus(PreparedRecords.LIFETIME).plusMillis(1);
    TestReviewer.refused(ErrorCode.RECORD_EXPIRED, () -> records.take(OWNER, waiting.id()));
    for (int i = 1; i < PreparedRecords.PER_OWNER; i++) add(OWNER);
    TestReviewer.refused(ErrorCode.TOO_MANY_RECORDS, () -> add(OWNER));
  }

  private PreparedRecord add(OwnerId owner) {
    return records.add(owner, RECORD, SOURCE);
  }
}
