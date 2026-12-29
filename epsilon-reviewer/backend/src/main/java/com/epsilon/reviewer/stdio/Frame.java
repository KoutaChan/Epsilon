package com.epsilon.reviewer.stdio;

import com.epsilon.reviewer.error.ErrorBody;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.json.Json;
import com.google.gson.JsonObject;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.Optional;

/**
 * デスクトップアプリとやり取りする 1 つのフレーム（protocol/stdio.ts）。[ヘッダーの長さ u32 BE][ヘッダー: UTF-8 の JSON][本文の長さ u32
 * BE][本文] の順に並ぶ。
 *
 * @param body 本文。無ければ長さ 0
 */
public record Frame(JsonObject header, byte[] body) {
  static final int HEADER_LIMIT = 16 * 1024 * 1024;
  static final int BODY_LIMIT = 32 * 1024 * 1024;

  static Frame of(JsonObject header) {
    return new Frame(header, new byte[0]);
  }

  /** エンジンが起動し、要求を受けられることを知らせる。 */
  public static Frame ready() {
    return event("ready");
  }

  /** エンジンが起動できなかったことを知らせる。 */
  public static Frame failed(ErrorBody error) {
    Frame failed = event("failed");
    failed.header.add("error", Json.GSON.toJsonTree(error));
    return failed;
  }

  private static Frame event(String name) {
    var header = new JsonObject();
    header.addProperty("event", name);
    return of(header);
  }

  /**
   * 次のフレームを読む。
   *
   * @return ストリームがフレームの切れ目で終わっていれば empty
   * @throws IOException 途中で切れたか、上限を超えたか、ヘッダーが JSON のオブジェクトでない。どれも、この先のフレームは読めない
   */
  static Optional<Frame> read(InputStream in) throws IOException {
    int first = in.read();
    if (first < 0) return Optional.empty();
    var data = new DataInputStream(in);
    int length = first << 24 | data.readUnsignedByte() << 16 | data.readUnsignedShort();
    byte[] header = read(data, length, HEADER_LIMIT);
    byte[] body = read(data, data.readInt(), BODY_LIMIT);
    try {
      return Optional.of(new Frame(Json.readObject(header, HEADER_LIMIT), body));
    } catch (ReviewerException malformed) {
      throw new IOException("A frame header is not a JSON object: " + malformed.getMessage());
    }
  }

  /** @param length 符号なしの 32 ビットの値 */
  private static byte[] read(DataInputStream in, int length, int limit) throws IOException {
    if (Integer.compareUnsigned(length, limit) > 0)
      throw new IOException(
          "A frame part of " + Integer.toUnsignedString(length) + " bytes exceeds " + limit + ".");
    byte[] bytes = in.readNBytes(length);
    if (bytes.length < length) throw new EOFException("The frame ended early.");
    return bytes;
  }

  /** @throws IllegalArgumentException 上限を超える。このときは何も書かない */
  public void write(OutputStream out) throws IOException {
    byte[] json = Json.write(header);
    if (json.length > HEADER_LIMIT || body.length > BODY_LIMIT)
      throw new IllegalArgumentException(
          "A frame of " + json.length + " + " + body.length + " bytes exceeds the limits.");
    var data = new DataOutputStream(out);
    data.writeInt(json.length);
    data.write(json);
    data.writeInt(body.length);
    data.write(body);
    data.flush();
  }
}
