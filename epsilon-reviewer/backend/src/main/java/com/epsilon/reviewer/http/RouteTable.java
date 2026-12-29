package com.epsilon.reviewer.http;

import com.epsilon.reviewer.api.Operation;
import com.epsilon.reviewer.api.Operations;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/** 要求のメソッドとパスから、操作と、パスに書かれた値を探す。 */
final class RouteTable {
  private final List<Entry> entries;

  RouteTable(Operations operations) {
    entries =
        operations.all().stream()
            .filter(operation -> operation.route() != null)
            .map(operation -> new Entry(operation, operation.route().path().split("/")))
            .toList();
  }

  /** @param parameters パスに書かれた、要求のフィールドの値 */
  record Match(Operation<?> operation, Map<String, String> parameters) {}

  /**
   * @param rawPath URL デコードする前のパス
   * @throws ReviewerException not_found
   */
  Match find(String method, String rawPath) {
    String[] segments = rawPath.split("/", -1);
    return entries.stream()
        .flatMap(entry -> entry.match(method, segments).stream())
        .findFirst()
        .orElseThrow(() -> new ReviewerException(ErrorCode.NOT_FOUND));
  }

  private record Entry(Operation<?> operation, String[] template) {
    Optional<Match> match(String method, String[] segments) {
      if (!operation.route().method().equals(method) || template.length != segments.length)
        return Optional.empty();
      Map<String, String> parameters = new HashMap<>();
      for (int i = 0; i < segments.length; i++) {
        String part = template[i];
        if (part.startsWith("{"))
          parameters.put(part.substring(1, part.length() - 1), decode(segments[i]));
        else if (!part.equals(segments[i])) return Optional.empty();
      }
      return Optional.of(new Match(operation, parameters));
    }
  }

  /** デコードできない値はそのまま返す。形の正しくない id として、操作が断る。 */
  private static String decode(String segment) {
    try {
      return URLDecoder.decode(segment.replace("+", "%2B"), StandardCharsets.UTF_8);
    } catch (IllegalArgumentException malformed) {
      return segment;
    }
  }
}
