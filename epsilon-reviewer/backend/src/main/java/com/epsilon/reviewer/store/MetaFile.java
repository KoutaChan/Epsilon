package com.epsilon.reviewer.store;

import com.epsilon.reviewer.document.ResultWriter;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.id.OwnerId;
import com.epsilon.reviewer.json.Json;
import com.epsilon.reviewer.json.StrictRecords;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * 読んだ meta.json。結果の id とオーナーは確かめてあるが、残りの中身は {@link #meta} を呼ぶまで確かめない。id とオーナーが分かれば、
 * 形式の合わない結果でも、誰の結果が読めなかったかを覚えておける。
 *
 * @param owner オーナーの id
 */
record MetaFile(String owner, JsonObject json) {
  /** meta.json のサイズの上限（バイト）。 */
  private static final int LIMIT = 64 * 1024;

  /**
   * meta.json を読み、結果の id とオーナーを確かめる。
   *
   * @param resultId 結果のフォルダーの名前
   * @throws IOException 読めない、または上限より大きい
   * @throws ReviewerException JSON のオブジェクトでない
   * @throws IllegalArgumentException resultId がフォルダーの名前と違う、またはオーナーの id の形でない
   */
  static MetaFile read(Path path, String resultId) throws IOException {
    if (Files.size(path) > LIMIT) throw new IOException("meta.json is too large.");
    JsonObject json = Json.readObject(Files.readAllBytes(path), LIMIT);
    if (!json.has("resultId")
        || !json.get("resultId").isJsonPrimitive()
        || !resultId.equals(json.get("resultId").getAsString()))
      throw new IllegalArgumentException("meta.json names another result.");
    JsonElement ownerField = json.get("owner");
    String owner =
        ownerField != null && ownerField.isJsonPrimitive() ? ownerField.getAsString() : null;
    if (!OwnerId.isValid(owner)) throw new IllegalArgumentException("Invalid owner ID.");
    return new MetaFile(owner, json);
  }

  /**
   * 中身を厳密に読む。
   *
   * @throws ReviewerException フィールドが {@link ResultMeta} に合わない
   * @throws IllegalArgumentException 形式の番号が今の文書の形式と違う、または model か record が無い
   */
  ResultMeta meta() {
    ResultMeta meta = StrictRecords.read(json, ResultMeta.class);
    if (meta.format() != ResultWriter.FORMAT)
      throw new IllegalArgumentException("Unsupported format " + meta.format() + ".");
    if (meta.model() == null || meta.record() == null)
      throw new IllegalArgumentException("meta.json has no model or record.");
    return meta;
  }

  /**
   * 新しい meta.json を書き、ディスクに同期する。
   *
   * @throws IOException 書けない、または {@link #read} で読める大きさを超える（このときは何も書かない）
   */
  static void write(Path path, ResultMeta meta) throws IOException {
    byte[] json = Json.write(meta);
    if (json.length > LIMIT) throw new IOException("meta.json is too large.");
    ResultFiles.write(path, json);
  }
}
