package com.epsilon.reviewer.id;

import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;

/** 読み込んだ牌譜の id。小文字で書いた UUID。 */
public record RecordId(String value) {
  public RecordId {
    if (!LowercaseUuid.matches(value)) throw new IllegalArgumentException("Invalid record ID.");
  }

  /** @throws ReviewerException record_expired（UUID の形でない） */
  public static RecordId parse(String text) {
    if (!LowercaseUuid.matches(text)) throw new ReviewerException(ErrorCode.RECORD_EXPIRED);
    return new RecordId(text);
  }

  public static RecordId random() {
    return new RecordId(LowercaseUuid.random());
  }
}
