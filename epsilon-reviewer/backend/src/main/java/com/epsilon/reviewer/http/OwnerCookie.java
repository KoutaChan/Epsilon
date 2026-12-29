package com.epsilon.reviewer.http;

import com.epsilon.reviewer.id.OwnerId;
import java.security.SecureRandom;
import java.util.Base64;
import java.util.List;
import java.util.regex.Pattern;

/** オーナーを見分ける Cookie。値は 32 バイトの乱数で、オーナーの id はその SHA-256。保存した結果から Cookie の値は分からない。 */
final class OwnerCookie {
  static final String NAME = "epsilon_reviewer_owner";

  /** 32 バイトを base64url でパディングなしに書いたもの。 */
  private static final Pattern KEY = Pattern.compile("[A-Za-z0-9_-]{43}");

  private final String attributes;
  private final SecureRandom random = new SecureRandom();

  /** @param https 画面を https で公開しているか */
  OwnerCookie(boolean https) {
    attributes = "; Path=/; HttpOnly; SameSite=Lax; Max-Age=31536000" + (https ? "; Secure" : "");
  }

  /** 要求の Cookie のオーナーを返す。正しい形の Cookie が無ければ発行する。 */
  OwnerId resolve(Exchange exchange) {
    String key = find(exchange.request().getOrDefault("Cookie", List.of()));
    if (key == null) {
      byte[] bytes = new byte[32];
      random.nextBytes(bytes);
      key = Base64.getUrlEncoder().withoutPadding().encodeToString(bytes);
      exchange.response().add("Set-Cookie", NAME + "=" + key + attributes);
    }
    return OwnerId.fromCookieKey(key);
  }

  /** 正しい形の値のうち、最後のもの。無ければ null。 */
  private static String find(List<String> headers) {
    String found = null;
    for (String header : headers)
      for (String item : header.split(";")) {
        String[] pair = item.trim().split("=", 2);
        if (pair.length == 2 && pair[0].equals(NAME) && KEY.matcher(pair[1]).matches())
          found = pair[1];
      }
    return found;
  }
}
