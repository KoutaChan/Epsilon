package com.epsilon.prism.train.run;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertThrows;
import static org.testng.Assert.assertTrue;

import com.epsilon.agent.run.DurableFiles;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.testng.annotations.AfterMethod;
import org.testng.annotations.BeforeMethod;
import org.testng.annotations.Test;

/** 公開物は、中身を書き終えた物だけが番号で見える。 */
public class NumberedTest {

  private Path root;
  private Numbered numbered;

  @BeforeMethod
  public void create() throws IOException {
    root = Files.createTempDirectory("numbered");
    numbered = new Numbered(root.resolve("snapshots"));
  }

  @AfterMethod
  public void delete() throws IOException {
    DurableFiles.delete(root);
  }

  private void publish(int number) throws IOException {
    numbered.publish(
        number, directory -> Files.writeString(directory.resolve("content"), "" + number));
  }

  @Test
  public void onlyFinishedPublicationsAreVisible() throws IOException {
    assertEquals(numbered.latest(), -1);
    publish(0);
    assertThrows(
        IOException.class,
        () ->
            numbered.publish(
                1,
                directory -> {
                  Files.writeString(directory.resolve("content"), "half");
                  throw new IOException("interrupted");
                }));
    assertEquals(numbered.numbers(), List.of(0));
    publish(1);
    assertEquals(numbered.latest(), 1);
    assertEquals(Files.readString(numbered.path(1).resolve("content")), "1");
  }

  @Test
  public void rewindingRemovesTheNewerPublicationsAndWhatIsLeftHalfway() throws IOException {
    for (int number = 0; number < 4; number++) publish(number);
    Path parent = root.resolve("snapshots");
    Files.createDirectories(parent.resolve(".00007/model"));
    Files.createDirectories(parent.resolve(".backup/00001"));
    numbered.rewind(1);
    assertEquals(numbered.numbers(), List.of(0, 1));
    assertTrue(Files.exists(parent.resolve(".backup/00001")));
    try (var left = Files.list(parent)) {
      assertEquals(left.count(), 3);
    }
  }

  @Test
  public void aDeletedPublicationCanBePublishedAgain() throws IOException {
    publish(0);
    numbered.delete(0);
    numbered.delete(0);
    assertEquals(numbered.latest(), -1);
    publish(0);
    assertEquals(numbered.numbers(), List.of(0));
  }

  @Test
  public void numbersMayGrowBeyondFiveDigits() throws IOException {
    for (int number : new int[] {99_999, 100_000, 1_000_000}) publish(number);
    assertEquals(numbered.numbers(), List.of(99_999, 100_000, 1_000_000));
    numbered.rewind(99_999);
    assertEquals(numbered.latest(), 99_999);
    publish(100_000);
    assertEquals(numbered.latest(), 100_000);
  }
}
