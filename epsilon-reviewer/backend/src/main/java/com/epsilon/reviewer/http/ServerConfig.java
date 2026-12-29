package com.epsilon.reviewer.http;

import java.net.URI;
import java.nio.file.Path;
import java.util.Set;

/**
 * HTTP サーバの設定。
 *
 * @param host バインドするアドレス
 * @param port バインドするポート。0 なら空いているポート
 * @param origin 画面を公開する origin。null なら http://host:port
 * @param webDir 画面のファイルのフォルダー（web/dist）。null なら画面を配らない
 */
public record ServerConfig(String host, int port, URI origin, Path webDir) {
  /**
   * origin を読む。
   *
   * @param text http(s)://host[:port]。後ろに / が付いていてもよい
   * @throws IllegalArgumentException 形が正しくない
   */
  public static URI parseOrigin(String text) {
    URI origin = URI.create(text);
    if (!Set.of("http", "https").contains(origin.getScheme())
        || origin.getHost() == null
        || origin.getUserInfo() != null
        || origin.getRawQuery() != null
        || origin.getFragment() != null
        || !Set.of("", "/").contains(origin.getPath()))
      throw new IllegalArgumentException("expected http(s)://host[:port]");
    return URI.create(origin.getScheme() + "://" + origin.getRawAuthority());
  }

  /** @param bound 実際にバインドしたポート */
  public URI publicOrigin(int bound) {
    if (origin != null) return origin;
    String name = host.contains(":") && !host.startsWith("[") ? "[" + host + "]" : host;
    return URI.create("http://" + name + ":" + bound);
  }
}
