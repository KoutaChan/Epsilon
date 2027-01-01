package com.epsilon.prism.train.compare;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertThrows;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.stream.IntStream;
import org.testng.annotations.AfterClass;
import org.testng.annotations.BeforeClass;
import org.testng.annotations.Test;

/** 組のファイルに書いた比較は、そのままの中身で戻る。壊れたファイルは読まない。 */
public class CohortFileTest {

  private Path path;

  @BeforeClass
  public void create() throws IOException {
    path = Files.createTempFile("cohort", ".bin");
  }

  @AfterClass
  public void delete() throws IOException {
    Files.delete(path);
  }

  private static List<Comparison> comparisons(int count, int seats) {
    return IntStream.range(0, count).mapToObj(id -> Comparisons.of(id, seats)).toList();
  }

  @Test
  public void comparisonsReadBackUnchanged() throws IOException {
    try (var file = new CohortFile()) {
      for (int seats : new int[] {4, 3}) {
        for (int count : new int[] {1, 0, 3072, 123}) {
          List<Comparison> written = comparisons(count, seats);
          CohortFile.write(path, seats, written);
          assertEquals(
              CohortFile.header(path), new CohortFile.Header(count, (int) Files.size(path)));
          file.read(path);
          assertEquals(file.size(), count);
          for (int i = 0; i < count; i++) {
            Comparisons.assertSame(file.get(i), written.get(i));
            Comparisons.assertSame(Comparison.read(file.copy(i, null), seats), written.get(i));
          }
        }
      }
    }
  }

  @Test
  public void damagedFilesAreRejected() throws IOException {
    try (var file = new CohortFile()) {
      CohortFile.write(path, 4, comparisons(123, 4));
      byte[] whole = Files.readAllBytes(path);
      for (int length : new int[] {0, 8, whole.length - 1, whole.length + 1}) {
        Files.write(path, Arrays.copyOf(whole, length));
        assertThrows(IOException.class, () -> file.read(path));
      }
      for (int at : new int[] {0, 4, 8, 12, 16, whole.length / 2, whole.length - 1}) {
        byte[] damaged = whole.clone();
        damaged[at] ^= 1;
        Files.write(path, damaged);
        assertThrows(IOException.class, () -> file.read(path));
      }
    }
  }
}
