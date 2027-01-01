package com.epsilon.prism.train.run;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertThrows;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import org.testng.annotations.AfterClass;
import org.testng.annotations.BeforeClass;
import org.testng.annotations.Test;

/** 状態のファイルは、書いた順の値をそのまま返し、欠けた物と壊れた物は中身を使わずに断る。 */
public class StateFileTest {

  private Path path;

  @BeforeClass
  public void create() throws IOException {
    path = Files.createTempFile("state", ".bin");
  }

  @AfterClass
  public void delete() throws IOException {
    Files.delete(path);
  }

  private static float[] values(int count) {
    var values = new float[count];
    for (int i = 0; i < count; i++) values[i] = i * .5f - 7;
    return values;
  }

  @Test
  public void valuesReadBackInOrder() throws IOException {
    float[] values = values(300_000);
    StateFile.write(
        path,
        out -> {
          out.writeLong(5);
          StateFile.writeFloats(out, values);
          StateFile.writeFloats(out, new float[0]);
        });
    StateFile.read(
        path,
        in -> {
          assertEquals(in.readLong(), 5);
          assertEquals(StateFile.readFloats(in, values.length), values);
          assertEquals(StateFile.readFloats(in, 0), new float[0]);
        });
  }

  @Test
  public void theNextSaveReusesTheInterruptedStateFile() throws IOException {
    StateFile.write(path, out -> out.writeInt(1));
    Path pending = path.resolveSibling("." + path.getFileName() + ".tmp");
    Files.write(pending, new byte[2 << 20]);
    try {
      assertThrows(
          IOException.class,
          () ->
              StateFile.write(
                  path,
                  out -> {
                    assertEquals(Files.size(pending), 0);
                    throw new IOException("Interrupted");
                  }));
      StateFile.read(path, in -> assertEquals(in.readInt(), 1));
      Files.writeString(pending, "incomplete");
      StateFile.write(path, out -> out.writeInt(2));
      assertFalse(Files.exists(pending));
      StateFile.read(path, in -> assertEquals(in.readInt(), 2));
    } finally {
      Files.deleteIfExists(pending);
    }
  }

  @Test
  public void damagedStatesAreRejected() throws IOException {
    StateFile.write(path, out -> StateFile.writeFloats(out, values(100)));
    byte[] whole = Files.readAllBytes(path);
    for (int length : new int[] {0, 7, whole.length - 1, whole.length + 1}) {
      Files.write(path, Arrays.copyOf(whole, length));
      assertThrows(IOException.class, () -> StateFile.read(path, in -> {}));
    }
    byte[] damaged = whole.clone();
    damaged[whole.length / 2] ^= 1;
    Files.write(path, damaged);
    assertThrows(IOException.class, () -> StateFile.read(path, in -> {}));
  }
}
