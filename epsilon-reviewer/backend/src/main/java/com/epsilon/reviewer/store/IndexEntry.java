package com.epsilon.reviewer.store;

import com.epsilon.reviewer.document.ResultMeta;
import com.epsilon.reviewer.document.ResultWriter;
import com.epsilon.reviewer.id.OwnerId;
import com.epsilon.reviewer.json.Json;
import com.epsilon.reviewer.json.StrictRecords;
import com.google.gson.JsonObject;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;

/**
 * 保存した結果 1 件の見出し（meta.json）。オーナーは分かるが形の合わない結果も、開こうとしたオーナーに理由を伝えるために、見出しの代わりに
 * 理由を入れて残す。
 *
 * @param meta 見出し。形が合わなければ null
 * @param problem 形が合わない理由。合えば null
 */
record IndexEntry(String owner, ResultMeta meta, String problem) {
  /** meta.json の大きさの上限（バイト）。 */
  private static final int LIMIT = 64 * 1024;

  static IndexEntry of(ResultMeta meta) {
    return new IndexEntry(meta.owner(), meta, null);
  }

  /**
   * 結果のフォルダーから meta.json を読む。
   *
   * @throws IOException 読めないか、上限より大きい
   * @throws RuntimeException フォルダーと別の結果のものか、オーナーが分からない
   */
  static IndexEntry read(Path folder) throws IOException {
    Path file = folder.resolve(DataDirectory.META);
    if (Files.size(file) > LIMIT) throw new IOException("meta.json is too large.");
    JsonObject json = Json.readObject(Files.readAllBytes(file), LIMIT);
    if (!json.has("resultId")
        || !folder.getFileName().toString().equals(json.get("resultId").getAsString()))
      throw new IllegalArgumentException("meta.json names another result.");
    if (!json.has("owner")) throw new IllegalArgumentException("meta.json names no owner.");
    String owner = new OwnerId(json.get("owner").getAsString()).value();
    try {
      return of(meta(json));
    } catch (RuntimeException mismatch) {
      return new IndexEntry(owner, null, mismatch.getMessage());
    }
  }

  private static ResultMeta meta(JsonObject json) {
    ResultMeta meta = StrictRecords.read(json, ResultMeta.class);
    if (meta.format() != ResultWriter.FORMAT)
      throw new IllegalArgumentException("Unsupported format " + meta.format() + ".");
    if (meta.model() == null || meta.record() == null)
      throw new IllegalArgumentException("meta.json has no model or record.");
    Instant.parse(meta.createdAt());
    return meta;
  }

  /** @throws IOException 書けないか、{@link #read} で読める大きさを超える（このときは何も書かない） */
  static void write(Path folder, ResultMeta meta) throws IOException {
    byte[] json = Json.write(meta);
    if (json.length > LIMIT) throw new IOException("meta.json is too large.");
    StoredFile.write(folder.resolve(DataDirectory.META), json);
  }
}
