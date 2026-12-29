package com.epsilon.reviewer.record;

import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.InetAddress;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.net.http.HttpResponse.BodyHandlers;
import java.net.http.HttpTimeoutException;
import java.time.Duration;
import java.util.Objects;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.zip.GZIPInputStream;

/**
 * 天鳳から牌譜を取る。接続するのは天鳳のホストの公開アドレスだけで、リダイレクトも同じホストとポートへのものだけを追う。30 秒で終わらなければ
 * 打ち切る。
 */
public final class TenhouFetcher implements AutoCloseable {
  private static final int LIMIT = RecordImporter.RECORD_LIMIT;
  private static final int MAX_REDIRECTS = 3;
  private static final Duration CONNECT_TIMEOUT = Duration.ofSeconds(10);
  private static final Duration DEADLINE = Duration.ofSeconds(30);

  private final URI origin;
  private final boolean publicAddressesOnly;
  private final ExecutorService downloads = Executors.newVirtualThreadPerTaskExecutor();
  private final HttpClient client =
      HttpClient.newBuilder()
          .connectTimeout(CONNECT_TIMEOUT)
          .followRedirects(HttpClient.Redirect.NEVER)
          .build();

  public TenhouFetcher() {
    this(URI.create("https://tenhou.net"), true);
  }

  /**
   * @param origin 牌譜を取るホスト（scheme://host[:port]）
   * @param publicAddressesOnly ホストのアドレスが、ループバックやプライベートでない公開のアドレスであることを確かめるか
   */
  TenhouFetcher(URI origin, boolean publicAddressesOnly) {
    this.origin = origin;
    this.publicAddressesOnly = publicAddressesOnly;
  }

  /**
   * @throws ReviewerException record_not_found・record_access_denied・record_too_large・fetch_timeout・fetch_failed
   */
  public byte[] fetch(TenhouLogId id) {
    Future<byte[]> download = downloads.submit(() -> download(origin.resolve(id.path())));
    try {
      return download.get(DEADLINE.toMillis(), TimeUnit.MILLISECONDS);
    } catch (TimeoutException late) {
      throw new ReviewerException(ErrorCode.FETCH_TIMEOUT);
    } catch (InterruptedException stopped) {
      Thread.currentThread().interrupt();
      throw new ReviewerException(ErrorCode.SHUTTING_DOWN);
    } catch (ExecutionException failure) {
      throw switch (failure.getCause()) {
        case ReviewerException known -> known;
        case HttpTimeoutException late -> new ReviewerException(ErrorCode.FETCH_TIMEOUT);
        case Throwable cause -> failed(cause.toString());
      };
    } finally {
      download.cancel(true);
    }
  }

  @Override
  public void close() {
    downloads.shutdownNow();
    client.close();
  }

  private byte[] download(URI first) throws IOException, InterruptedException {
    URI uri = first;
    for (int redirects = 0; redirects <= MAX_REDIRECTS; redirects++) {
      requireAllowed(uri);
      HttpRequest request =
          HttpRequest.newBuilder(uri)
              .timeout(DEADLINE)
              .header("User-Agent", "EpsilonReviewer/1.0")
              .header("Accept-Encoding", "gzip")
              .build();
      HttpResponse<InputStream> response = client.send(request, BodyHandlers.ofInputStream());
      try (InputStream body = response.body()) {
        int status = response.statusCode();
        if (status == 200) return read(response, body);
        if (status == 401 || status == 403)
          throw new ReviewerException(ErrorCode.RECORD_ACCESS_DENIED);
        if (status == 404) throw new ReviewerException(ErrorCode.RECORD_NOT_FOUND);
        if (status < 300 || status > 399)
          throw failed("The record service returned status " + status + ".");
        uri =
            uri.resolve(
                response
                    .headers()
                    .firstValue("Location")
                    .orElseThrow(() -> failed("The redirect has no destination.")));
      }
    }
    throw failed("The record service redirected too many times.");
  }

  private void requireAllowed(URI uri) throws IOException {
    if (!Objects.equals(origin.getScheme(), uri.getScheme())
        || !Objects.equals(origin.getHost(), uri.getHost())
        || origin.getPort() != uri.getPort()
        || uri.getUserInfo() != null)
      throw failed("The record service redirected outside of itself.");
    if (!publicAddressesOnly) return;
    for (InetAddress address : InetAddress.getAllByName(uri.getHost()))
      if (address.isAnyLocalAddress()
          || address.isLoopbackAddress()
          || address.isLinkLocalAddress()
          || address.isSiteLocalAddress()
          || address.isMulticastAddress())
        throw failed("The record service resolved to a disallowed address.");
  }

  /** 受け取ったバイト列も、gzip を展開した牌譜も、上限まで読む。 */
  private static byte[] read(HttpResponse<?> response, InputStream body) throws IOException {
    byte[] received = limited(body);
    String encoding = response.headers().firstValue("Content-Encoding").orElse("");
    if (!encoding.equalsIgnoreCase("gzip")) return received;
    try (var gzip = new GZIPInputStream(new ByteArrayInputStream(received))) {
      return limited(gzip);
    }
  }

  private static byte[] limited(InputStream in) throws IOException {
    byte[] bytes = in.readNBytes(LIMIT + 1);
    if (bytes.length > LIMIT) throw new ReviewerException(ErrorCode.RECORD_TOO_LARGE);
    return bytes;
  }

  private static ReviewerException failed(String message) {
    return new ReviewerException(ErrorCode.FETCH_FAILED, message);
  }
}
