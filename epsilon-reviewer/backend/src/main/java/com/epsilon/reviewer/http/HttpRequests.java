package com.epsilon.reviewer.http;

import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.sun.net.httpserver.Headers;
import com.sun.net.httpserver.HttpExchange;
import java.io.IOException;
import java.io.InputStream;
import java.util.List;
import java.util.Locale;

/** リクエストの本文と、Content-Type・Accept-Encoding・If-None-Match のヘッダーを読む。 */
final class HttpRequests {
  private HttpRequests() {}

  /** @throws ReviewerException invalid_request（Content-Type が {@code type} で始まらない） */
  static void requireType(HttpExchange exchange, String type) {
    String header = exchange.getRequestHeaders().getFirst("Content-Type");
    if (header == null || !header.toLowerCase(Locale.ROOT).startsWith(type))
      throw new ReviewerException(ErrorCode.INVALID_REQUEST, "Expected " + type + " content.");
  }

  /**
   * 本文を上限まで読む。Content-Length があれば、その大きさの配列へ一度に読む。
   *
   * @param limit 受け付ける最大のバイト数
   * @param tooLarge 上限を超えたときのエラーコード
   * @throws ReviewerException {@code tooLarge}（上限を超えた）、invalid_request（Content-Length が数でない、または本文がそれより短い）
   */
  static byte[] body(HttpExchange exchange, int limit, ErrorCode tooLarge) throws IOException {
    String declared = exchange.getRequestHeaders().getFirst("Content-Length");
    try (InputStream in = exchange.getRequestBody()) {
      if (declared == null) {
        byte[] body = in.readNBytes(limit + 1);
        if (body.length > limit) throw new ReviewerException(tooLarge);
        return body;
      }
      long length;
      try {
        length = Long.parseLong(declared.trim());
      } catch (NumberFormatException failure) {
        throw new ReviewerException(ErrorCode.INVALID_REQUEST, "Invalid Content-Length.");
      }
      if (length > limit) throw new ReviewerException(tooLarge);
      byte[] body = new byte[(int) length];
      if (in.readNBytes(body, 0, body.length) != body.length)
        throw new ReviewerException(ErrorCode.INVALID_REQUEST, "The request body ended early.");
      return body;
    }
  }

  /**
   * 相手がその圧縮形式（{@code coding}）を受け付けるかを、Accept-Encoding から決める。全ての Accept-Encoding ヘッダーの
   * 全ての項目を読み、その形式と * のそれぞれについて最後に出た q を取る（q が無ければ 1、形の正しくない q は 0）。その形式の
   * q があればそれを、無ければ * の q を使い、0 &lt; q ≤ 1 なら受け付ける。
   */
  static boolean accepts(Headers request, String coding) {
    Double named = null;
    Double wildcard = null;
    for (String header : request.getOrDefault("Accept-Encoding", List.of())) {
      for (String entry : header.split(",")) {
        String[] parameters = entry.trim().split(";");
        String name = parameters[0].trim();
        if (!name.equalsIgnoreCase(coding) && !name.equals("*")) continue;
        double quality = 1;
        for (int i = 1; i < parameters.length; i++) {
          String parameter = parameters[i].trim();
          if (parameter.startsWith("q="))
            try {
              quality = Double.parseDouble(parameter.substring(2));
            } catch (NumberFormatException failure) {
              quality = 0;
            }
        }
        if (name.equalsIgnoreCase(coding)) named = quality;
        else wildcard = quality;
      }
    }
    Double quality = named != null ? named : wildcard;
    return quality != null && quality > 0 && quality <= 1;
  }

  /** If-None-Match が {@code tag} と合うか（弱い比較で、* は何とでも合う）。 */
  static boolean matchesETag(Headers request, String tag) {
    String opaque = opaque(tag);
    for (String header : request.getOrDefault("If-None-Match", List.of()))
      for (String candidate : header.split(",")) {
        String value = candidate.trim();
        if (value.equals("*") || opaque(value).equals(opaque)) return true;
      }
    return false;
  }

  private static String opaque(String tag) {
    return tag.startsWith("W/") ? tag.substring(2) : tag;
  }
}
