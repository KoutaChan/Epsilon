package com.epsilon.reviewer.id;

import java.util.UUID;
import java.util.regex.Pattern;

/** id の値に使う、小文字で書いた UUID（16 進で 8-4-4-4-12 桁）。 */
final class LowercaseUuid {
  private static final Pattern FORM =
      Pattern.compile("[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}");

  private LowercaseUuid() {}

  /** 小文字の UUID の形なら true。null は false。 */
  static boolean matches(String text) {
    return text != null && FORM.matcher(text).matches();
  }

  static String random() {
    return UUID.randomUUID().toString();
  }
}
