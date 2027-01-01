package com.epsilon.reviewer.store;

import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.reviewer.document.ResultMeta;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.json.Json;
import com.google.gson.JsonObject;
import com.google.gson.stream.JsonReader;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.UUID;
import java.util.zip.GZIPInputStream;

/** 保存した結果 1 件。ファイルは、中身を求められたときに読む。 */
public final class StoredResult {
  private final ResultStore store;
  private final ResultMeta meta;
  private final ErrorCode missing;

  /** @param missing 見つけた後に消されていたときのエラーコード */
  StoredResult(ResultStore store, ResultMeta meta, ErrorCode missing) {
    this.store = store;
    this.meta = meta;
    this.missing = missing;
  }

  public ResultMeta meta() {
    return meta;
  }

  /**
   * 解析結果の文書を、保存した gzip のまま読む。
   *
   * @throws ReviewerException result_not_found か share_not_found（見つけた後に消された）
   */
  public byte[] document() {
    return store.read(meta, DataDirectory.DOCUMENT, missing);
  }

  /**
   * 解析したモデルが学んだ最終順位の報酬を、文書の先頭の model から読む。
   *
   * @return 文書に報酬が無ければ null
   * @throws ReviewerException {@link #document} が投げるもの
   */
  public RankReward reward() {
    try (var json =
        new JsonReader(
            new InputStreamReader(
                new GZIPInputStream(new ByteArrayInputStream(document())),
                StandardCharsets.UTF_8))) {
      json.beginObject();
      while (!json.nextName().equals("model")) json.skipValue();
      JsonObject model = Json.GSON.fromJson(json, JsonObject.class);
      return Json.GSON.fromJson(model.get("reward"), RankReward.class);
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    }
  }

  /**
   * 元の牌譜を、展開して読む。
   *
   * @throws ReviewerException result_not_found か share_not_found（見つけた後に消された）
   */
  public byte[] record() {
    byte[] gzip = store.read(meta, DataDirectory.RECORD, missing);
    try (var in = new GZIPInputStream(new ByteArrayInputStream(gzip))) {
      return in.readAllBytes();
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    }
  }

  /**
   * 文書をファイルに書き出す。隣に作った一時ファイルへ書いてから置き換えるので、途中で失敗しても、前からあるファイルは変わらない。
   *
   * @param target 書き出すファイルの絶対パス。フォルダーは既にあること
   * @throws ReviewerException invalid_request と、{@link #document} が投げるもの
   */
  public void export(Path target) {
    if (!target.isAbsolute()
        || target.getParent() == null
        || !Files.isDirectory(target.getParent()))
      throw new ReviewerException(
          ErrorCode.INVALID_REQUEST, "path must be an absolute file path in an existing folder.");
    byte[] document = document();
    Path temporary = target.resolveSibling(target.getFileName() + "." + UUID.randomUUID() + ".tmp");
    try {
      try {
        Files.write(temporary, document);
        Files.move(
            temporary, target, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
      } finally {
        Files.deleteIfExists(temporary);
      }
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    }
  }
}
