package com.epsilon.reviewer.id;

import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;

/** 解析結果の id。共有リンクの id も同じ値を使う。小文字で書いた UUID。 */
public record ResultId(String value) {
  public ResultId {
    if (!isValid(value)) throw new IllegalArgumentException("Invalid result ID.");
  }

  /** @param notFound 形が違うときに返すエラーコード（オーナーとして開くなら result_not_found、共有リンクなら share_not_found） */
  public static ResultId parse(String text, ErrorCode notFound) {
    if (!isValid(text)) throw new ReviewerException(notFound);
    return new ResultId(text);
  }

  public static ResultId random() {
    return new ResultId(LowercaseUuid.random());
  }

  /** 結果の id の形なら true。null は false。 */
  public static boolean isValid(String text) {
    return LowercaseUuid.matches(text);
  }
}
