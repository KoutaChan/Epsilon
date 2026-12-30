package com.epsilon.reviewer.http;

import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.sun.net.httpserver.Headers;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * 画面のファイル（web/dist）を配る。起動時に、ビルドで圧縮しておいた .br と .gz も含めて全てメモリに読む。拡張子の無いパスは画面の URL とみなし、
 * index.html を返す。
 */
final class StaticFiles {
  private static final Logger LOG = LoggerFactory.getLogger(StaticFiles.class);
  private static final String INDEX = "index.html";
  private static final Map<String, String> TYPES =
      Map.of(
          "js", "text/javascript; charset=utf-8",
          "css", "text/css; charset=utf-8",
          "svg", "image/svg+xml",
          "html", "text/html; charset=utf-8",
          "woff2", "font/woff2",
          "png", "image/png",
          "json", "application/json");

  /** '/' で区切った相対パスから引く。 */
  private final Map<String, List<Variant>> files = new HashMap<>();

  /** @param directory 画面のファイルのフォルダー。null なら画面を配らない */
  StaticFiles(Path directory) throws IOException {
    if (directory == null) return;
    if (!Files.isDirectory(directory)) {
      LOG.warn("The web directory {} does not exist; the UI is unavailable.", directory);
      return;
    }
    Map<String, Path> paths = new TreeMap<>();
    try (var walk = Files.walk(directory)) {
      walk.filter(path -> Files.isRegularFile(path, LinkOption.NOFOLLOW_LINKS))
          .forEach(
              path -> paths.put(directory.relativize(path).toString().replace('\\', '/'), path));
    }
    for (Map.Entry<String, Path> entry : paths.entrySet()) {
      String name = entry.getKey();
      if (!name.endsWith(".br") && !name.endsWith(".gz"))
        files.put(
            name, variants(entry.getValue(), paths.get(name + ".br"), paths.get(name + ".gz")));
    }
    LOG.info("Serving {} web files from {}.", files.size(), directory);
  }

  /**
   * 1 つのファイルの、送れる形の 1 つ。
   *
   * @param encoding Content-Encoding。圧縮していなければ null
   */
  private record Variant(byte[] body, String encoding, String etag) {
    static Variant read(Path path, String encoding) throws IOException {
      byte[] body = Files.readAllBytes(path);
      try {
        byte[] hash = MessageDigest.getInstance("SHA-256").digest(body);
        return new Variant(body, encoding, "\"" + HexFormat.of().formatHex(hash, 0, 8) + "\"");
      } catch (NoSuchAlgorithmException failure) {
        throw new IllegalStateException(failure);
      }
    }
  }

  /** 送れる形を、使いたい順に並べる。本体より古い圧縮は前のビルドの残りなので使わない。 */
  private static List<Variant> variants(Path file, Path brotli, Path gzip) throws IOException {
    List<Variant> variants = new ArrayList<>();
    if (fresh(brotli, file)) variants.add(Variant.read(brotli, "br"));
    if (fresh(gzip, file)) variants.add(Variant.read(gzip, "gzip"));
    variants.add(Variant.read(file, null));
    return variants;
  }

  private static boolean fresh(Path compressed, Path file) throws IOException {
    return compressed != null
        && Files.getLastModifiedTime(compressed).compareTo(Files.getLastModifiedTime(file)) >= 0;
  }

  /** @throws ReviewerException not_found */
  void serve(Exchange exchange) throws IOException {
    if (!exchange.method().equals("GET") && !exchange.method().equals("HEAD"))
      throw new ReviewerException(ErrorCode.NOT_FOUND);
    String path = exchange.uri().getPath().substring(1);
    String name = files.containsKey(path) || path.contains(".") ? path : INDEX;
    List<Variant> variants = files.get(name);
    if (variants == null) throw new ReviewerException(ErrorCode.NOT_FOUND, "File not found.");
    Variant chosen =
        variants.stream()
            .filter(variant -> variant.encoding() == null || exchange.accepts(variant.encoding()))
            .findFirst()
            .orElseThrow();
    Headers headers = exchange.response();
    headers.set(
        "Content-Type",
        TYPES.getOrDefault(name.substring(name.lastIndexOf('.') + 1), "application/octet-stream"));
    headers.set("Cache-Control", cacheControl(name));
    headers.set("ETag", chosen.etag());
    headers.set("Vary", "Accept-Encoding");
    if (chosen.encoding() != null) headers.set("Content-Encoding", chosen.encoding());
    if (exchange.has(chosen.etag())) exchange.send(304);
    else exchange.send(200, chosen.body());
  }

  /** assets の名前は中身のハッシュを含むので、ずっとキャッシュしてよい。 */
  private static String cacheControl(String name) {
    if (name.startsWith("assets/")) return "public, max-age=31536000, immutable";
    if (name.startsWith("tiles/")) return "public, max-age=604800";
    return "no-cache";
  }
}
