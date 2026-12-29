package com.epsilon.reviewer.id;

import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;

/** 解析ジョブの id。小文字で書いた UUID。 */
public record JobId(String value) {
  public JobId {
    if (!LowercaseUuid.matches(value)) throw new IllegalArgumentException("Invalid job ID.");
  }

  /** @throws ReviewerException job_not_found（UUID の形でない） */
  public static JobId parse(String text) {
    if (!LowercaseUuid.matches(text)) throw new ReviewerException(ErrorCode.JOB_NOT_FOUND);
    return new JobId(text);
  }

  public static JobId random() {
    return new JobId(LowercaseUuid.random());
  }
}
