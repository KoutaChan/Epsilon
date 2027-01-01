package com.epsilon.prism.kernel;

import ai.djl.pytorch.jni.LibUtils;
import com.epsilon.base.torch.Torch;
import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;

/**
 * GPU で計算するカーネルの共有ライブラリ。
 *
 * <p>AMD の GPU では HIP、NVIDIA の GPU では CUDA のライブラリを使う。どちらも同じ関数を持ち、1 つの JVM が読み込むのは、DJL が読み込んだ
 * PyTorch と同じ GPU の物だけである。
 */
public final class KernelLibrary {

  /** 配列の添字を検査するライブラリを使うなら true にする、システムプロパティの名前。 */
  public static final String CHECKED_PROPERTY = "epsilon.prism.kernel.checked";

  private static final boolean WINDOWS = System.getProperty("os.name").startsWith("Windows");

  private static boolean loaded;

  private KernelLibrary() {}

  /**
   * ライブラリを読み込む。2 回目からは何もしない。
   *
   * @throws IllegalStateException jar にライブラリが無いとき、または PyTorch と違う GPU のランタイムに繋がったとき
   */
  public static synchronized void load() {
    if (loaded) return;
    Torch.engine(); // PyTorch と GPU のランタイムを先に読み込ませる
    String name = name(Path.of(LibUtils.getLibtorchPath()));
    if (Boolean.getBoolean(CHECKED_PROPERTY)) name += "_checked";
    String resource =
        (WINDOWS ? "/native/windows-x86_64/" : "/native/linux-x86_64/")
            + System.mapLibraryName(name);
    try (InputStream library = KernelLibrary.class.getResourceAsStream(resource)) {
      if (library == null) {
        throw new IllegalStateException("This build does not include the GPU kernels " + resource);
      }
      load(library, name);
    } catch (IOException failure) {
      throw new UncheckedIOException("Cannot load " + resource, failure);
    }
    requireRuntime();
    loaded = true;
  }

  /** PyTorch が使う GPU の、カーネルのライブラリの名前。 */
  private static String name(Path torch) {
    if (Files.isRegularFile(torch.resolve(System.mapLibraryName("torch_hip")))) return "prism_hip";
    if (Files.isRegularFile(torch.resolve(System.mapLibraryName("torch_cuda")))) {
      return "prism_cuda";
    }
    throw new IllegalStateException("PyTorch in " + torch + " does not support GPUs");
  }

  /** ライブラリをファイルに写して読み込む。 */
  private static void load(InputStream library, String name) throws IOException {
    Path file = WINDOWS ? windowsFile(name) : Files.createTempFile(name + '-', ".so");
    try {
      Files.copy(library, file, StandardCopyOption.REPLACE_EXISTING);
      System.load(file.toString());
    } finally {
      if (!WINDOWS) Files.delete(file);
    }
  }

  /** 写す先のファイル。Windows は読み込んだファイルを終了まで消せないので、終わったプロセスが残した物をここで消す。 */
  private static Path windowsFile(String name) throws IOException {
    Path directory =
        Files.createDirectories(Path.of(System.getProperty("java.io.tmpdir"), "epsilon-prism"));
    try (var files = Files.newDirectoryStream(directory, "prism_*-*.dll")) {
      for (Path file : files) {
        String used = file.getFileName().toString();
        long process = Long.parseLong(used, used.lastIndexOf('-') + 1, used.lastIndexOf('.'), 10);
        if (ProcessHandle.of(process).isEmpty()) Files.deleteIfExists(file);
      }
    }
    return directory.resolve(name + '-' + ProcessHandle.current().pid() + ".dll");
  }

  private static native void requireRuntime();

  /**
   * GPU の世代の名前を返す。先に {@link #load} を呼ぶ。
   *
   * @param device GPU の番号
   * @throws IllegalArgumentException その世代のカーネルを、ライブラリが持たないとき
   */
  public static native String architecture(int device);
}
