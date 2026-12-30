package com.epsilon.reviewer.record;

import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.id.OwnerId;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;

/** 牌譜を読み、再生して確かめてから {@link PreparedRecords} に預ける。 */
public final class RecordImporter {
  /** 牌譜の大きさの上限（バイト）。 */
  public static final int RECORD_LIMIT = 16 * 1024 * 1024;

  private final PreparedRecords records;
  private final TenhouFetcher tenhou;

  public RecordImporter(PreparedRecords records, TenhouFetcher tenhou) {
    this.records = records;
    this.tenhou = tenhou;
  }

  /** @throws ReviewerException record_too_large・invalid_record・too_many_records */
  public ImportedRecord bytes(OwnerId owner, byte[] bytes) {
    if (bytes.length > RECORD_LIMIT) throw new ReviewerException(ErrorCode.RECORD_TOO_LARGE);
    LoadedRecord record;
    try {
      record = LoadedRecord.read(bytes);
    } catch (IllegalArgumentException failure) {
      throw new ReviewerException(ErrorCode.INVALID_RECORD, failure.getMessage());
    }
    PreparedRecord prepared = records.add(owner, record, bytes);
    return new ImportedRecord(prepared.id().value(), record.summary());
  }

  /**
   * @param path 牌譜のファイルの絶対パス
   * @throws ReviewerException invalid_request（読めない）と {@link #bytes} が投げるもの
   */
  public ImportedRecord file(OwnerId owner, Path path) {
    if (!path.isAbsolute() || !Files.isRegularFile(path))
      throw new ReviewerException(
          ErrorCode.INVALID_REQUEST, "path must be the absolute path of a regular file.");
    try (InputStream in = Files.newInputStream(path)) {
      return bytes(owner, in.readNBytes(RECORD_LIMIT + 1));
    } catch (IOException failure) {
      throw new ReviewerException(ErrorCode.INVALID_REQUEST, "The file could not be read.");
    }
  }

  /** @throws ReviewerException {@link TenhouLogId}・{@link TenhouFetcher}・{@link #bytes} が投げるもの */
  public ImportedRecord tenhou(OwnerId owner, String url) {
    return bytes(owner, tenhou.fetch(TenhouLogId.parse(url)));
  }
}
