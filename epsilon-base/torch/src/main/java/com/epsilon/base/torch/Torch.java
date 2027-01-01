package com.epsilon.base.torch;

import ai.djl.Device;
import ai.djl.engine.Engine;
import ai.djl.pytorch.engine.PtEngine;
import ai.djl.pytorch.engine.PtNDManager;
import ai.djl.pytorch.engine.PtStream;
import ai.djl.util.Utils;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.net.JarURLConnection;
import java.net.URL;
import java.util.jar.JarEntry;

/**
 * ネットワークの計算に使う PyTorch。どのモジュールも、エンジンと配列のマネージャーと GPU のストリームをここから取る。
 *
 * <p>PyTorch を読み込む前に、次の既定値を決める。環境変数か DJL のシステムプロパティで指定してあれば、そちらに従う。
 *
 * <ul>
 *   <li>CPU の演算のスレッドは 1 つにする。小さなネットワークの計算を、多くのスレッドから同時に呼ぶため。
 *   <li>libtorch の種類は同梱した JNI に合わせる。DJL は機械の GPU だけから種類を決めるので、JNI と合わないことがあるため。
 *   <li>libtorch の中の、使わない部品を 2 つ読まない。Android 用の部品は Python のプロセスでしか読めず、GPU がネットワーク越しにファイルを読む部品は
 *       InfiniBand のライブラリーのある機械でしか読めないため。
 *   <li>DJL に利用状況を送らせない。送るかどうかを調べる通信で、起動が数秒止まるのも避ける。
 * </ul>
 */
public final class Torch {

  /** 読まない部品のファイル名。2 つ目の英数字は、PyTorch 2.11.0 の CUDA 12.8 用の配布物での名前。 */
  private static final String UNUSED_LIBRARIES = "libnnapi_backend.so,libcufile_rdma-5257f22c.so.1";

  static {
    if (unset("OMP_NUM_THREADS") && unset("MKL_NUM_THREADS")) {
      prefer("ai.djl.pytorch.num_threads", "1");
    }
    String flavor = bundledFlavor();
    if (flavor != null) prefer("PYTORCH_FLAVOR", flavor);
    prefer("PYTORCH_LIBRARY_EXCLUSION", UNUSED_LIBRARIES);
    prefer("OPT_OUT_TRACKING", "true");
  }

  private Torch() {}

  private static boolean unset(String variable) {
    String value = System.getenv(variable);
    return value == null || value.isBlank();
  }

  private static void prefer(String property, String value) {
    if (System.getProperty(property) == null) System.setProperty(property, value);
  }

  /** 同梱した JNI の種類。{@code cpu}・{@code cu128}・{@code rocm7.2} など。JNI の jar が無ければ null。 */
  private static String bundledFlavor() {
    URL source = Torch.class.getResource("/jnilib/pytorch.properties");
    if (source == null) return null;
    try {
      if (!(source.openConnection() instanceof JarURLConnection connection)) return null;
      connection.setUseCaches(false);
      String library = "/" + System.mapLibraryName("djl_torch");
      try (var jar = connection.getJarFile()) {
        return jar.stream()
            .map(JarEntry::getName)
            .filter(name -> name.startsWith("jnilib/") && name.endsWith(library))
            .map(name -> name.split("/")[2])
            .findFirst()
            .orElse(null);
      }
    } catch (IOException e) {
      throw new UncheckedIOException("Cannot read the bundled PyTorch JNI", e);
    }
  }

  /** 読み込む libtorch の種類。{@code cpu}・{@code cu128}・{@code rocm7.2} など。決まっていなければ null。 */
  public static String flavor() {
    return Utils.getEnvOrSystemProperty("PYTORCH_FLAVOR");
  }

  public static PtEngine engine() {
    return (PtEngine) Engine.getEngine(PtEngine.ENGINE_NAME);
  }

  /**
   * device の上に配列を作るマネージャー。呼んだ側が閉じる。
   *
   * @throws IllegalArgumentException PyTorch から見えない GPU のとき
   */
  public static PtNDManager manager(Device device) {
    requireVisible(device);
    return (PtNDManager) engine().newBaseManager(device);
  }

  /**
   * device の上で計算を順に流すストリーム。呼んだ側が閉じる。
   *
   * @throws IllegalArgumentException PyTorch から見えない GPU のとき
   */
  public static PtStream stream(Device device) {
    requireVisible(device);
    return engine().newStream(device);
  }

  private static void requireVisible(Device device) {
    if (!device.isGpu()) return;
    int gpus = engine().getGpuCount();
    if (device.getDeviceId() < gpus) return;
    throw new IllegalArgumentException(
        "gpu%d is not available: PyTorch for %s finds %d GPUs"
            .formatted(device.getDeviceId(), flavor(), gpus));
  }

  /** CPU の上に配列を作るマネージャー。呼んだ側が閉じる。 */
  public static PtNDManager cpu() {
    return manager(Device.cpu());
  }
}
