package com.epsilon.reviewer.stdio;

import com.epsilon.reviewer.api.Operation;
import com.epsilon.reviewer.api.Operation.RequestBody;
import com.epsilon.reviewer.api.Operations;
import com.epsilon.reviewer.api.Reply;
import com.epsilon.reviewer.error.ErrorBody;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.id.OwnerId;
import com.epsilon.reviewer.json.Json;
import com.epsilon.reviewer.store.StoredResult;
import com.google.gson.JsonObject;
import com.google.gson.JsonPrimitive;
import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.Executors;
import java.util.function.Function;
import java.util.stream.Collectors;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * デスクトップアプリの要求をフレームで受けて応答する。要求は {id, command, request} で、本文を持てるのは牌譜を受け取る操作だけ。応答は
 * {id, ok: true, response?} か {id, ok: false, error} で、終わった順に返す。文書は、保存した gzip を本文にして返す。
 */
public final class StdioHost {
  private static final Logger LOG = LoggerFactory.getLogger(StdioHost.class);

  /** 推論の作業領域はスレッドごとに作られるので、要求ごとにスレッドを作らず、決まった数を使い回す。 */
  private static final int THREADS = 8;

  private static final int BUFFER = 64 * 1024;

  private final Map<String, Operation<?>> operations;
  private final InputStream in;
  private final OutputStream out;

  public StdioHost(Operations operations, InputStream in, OutputStream out) {
    this.operations =
        operations.all().stream()
            .filter(Operation::stdio)
            .collect(Collectors.toMap(Operation::name, Function.identity()));
    this.in = new BufferedInputStream(in, BUFFER);
    this.out = new BufferedOutputStream(out, BUFFER);
  }

  /**
   * 入力が終わるまで要求を受け、処理中の要求が終わるのを待つ。
   *
   * @throws IOException 読めないフレームか、id の無い要求を受けた
   */
  public void run() throws IOException {
    var threads = Thread.ofPlatform().name("reviewer-stdio-", 1).factory();
    try (var requests = Executors.newFixedThreadPool(THREADS, threads)) {
      for (Optional<Frame> frame = Frame.read(in); frame.isPresent(); frame = Frame.read(in)) {
        Frame request = frame.get();
        long id = id(request.header());
        requests.execute(() -> answer(id, request));
      }
    }
  }

  private void answer(long id, Frame request) {
    try {
      Frame reply;
      try {
        reply = reply(id, request);
      } catch (ReviewerException refused) {
        reply = failure(id, ErrorBody.of(refused));
      }
      write(reply);
    } catch (IOException gone) {
      LOG.error("Could not write the reply to {}.", id, gone);
    } catch (RuntimeException | Error failure) {
      LOG.error("Could not answer the request {}.", id, failure);
      try {
        write(failure(id, ErrorBody.of(ErrorCode.SERVER_ERROR)));
      } catch (IOException gone) {
        LOG.error("Could not write the reply to {}.", id, gone);
      }
    }
  }

  private Frame reply(long id, Frame request) {
    Operation<?> operation = operation(request.header());
    boolean upload = operation.requestBody() == RequestBody.BINARY;
    if (!upload && request.body().length > 0)
      throw new ReviewerException(ErrorCode.INVALID_REQUEST, operation.name() + " takes no body.");
    if (!(request.header().get("request") instanceof JsonObject fields))
      throw new ReviewerException(ErrorCode.INVALID_REQUEST, "request must be an object.");
    var header = new JsonObject();
    header.addProperty("id", id);
    header.addProperty("ok", true);
    return switch (operation.run(OwnerId.LOCAL, fields, upload ? request.body() : null, null)) {
      case Reply.Json(Object value) -> {
        header.add("response", Json.GSON.toJsonTree(value));
        yield Frame.of(header);
      }
      case Reply.Empty() -> Frame.of(header);
      case Reply.Document(StoredResult result) -> new Frame(header, result.document());
      case Reply.Attachment attachment ->
          throw new IllegalStateException("Attachments are HTTP only.");
    };
  }

  private Operation<?> operation(JsonObject header) {
    String name =
        header.get("command") instanceof JsonPrimitive command ? command.getAsString() : "";
    Operation<?> operation = operations.get(name);
    if (operation == null)
      throw new ReviewerException(ErrorCode.INVALID_REQUEST, "Unknown command: " + name + ".");
    return operation;
  }

  private static Frame failure(long id, ErrorBody error) {
    var header = new JsonObject();
    header.addProperty("id", id);
    header.addProperty("ok", false);
    header.add("error", Json.GSON.toJsonTree(error));
    return Frame.of(header);
  }

  private void write(Frame frame) throws IOException {
    synchronized (out) {
      frame.write(out);
    }
  }

  /** @throws IOException id が正の整数でない。応答の返し先が無い */
  private static long id(JsonObject header) throws IOException {
    if (header.get("id") instanceof JsonPrimitive id && id.isNumber())
      try {
        long value = id.getAsBigDecimal().longValueExact();
        if (value > 0) return value;
      } catch (ArithmeticException fraction) {
        // 整数でない id は、この後で断る。
      }
    throw new IOException("A request frame has no positive integer id.");
  }
}
