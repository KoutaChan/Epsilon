package com.epsilon.agent.app;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.expectThrows;

import com.epsilon.agent.run.RunDirectory;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Comparator;
import java.util.stream.Stream;
import org.testng.annotations.Test;

/** 公開したバージョンの探し方を確かめる。 */
public class RunFilesTest {

  @Test
  public void theLatestSnapshotIsTheNewestCompleteVersion() throws IOException {
    Path root = Files.createTempDirectory("run");
    try {
      RunDirectory run = new RunDirectory(root);
      expectThrows(IOException.class, () -> RunFiles.latestSnapshot(root, "policy.json"));
      for (int version : new int[] {9, 12, 13}) {
        Files.createDirectories(run.snapshot(version));
      }
      Files.createDirectories(run.snapshots().resolve("notes"));
      expectThrows(IOException.class, () -> RunFiles.latestSnapshot(root, "policy.json"));
      Files.writeString(run.snapshot(9).resolve("policy.json"), "{}");
      Files.writeString(run.snapshot(12).resolve("policy.json"), "{}");
      assertEquals(run.snapshot(12), root.resolve("snapshots").resolve("00012"));
      assertEquals(RunFiles.latestSnapshot(root, "policy.json"), run.snapshot(12));
      Files.createDirectories(run.snapshot(100_000));
      Files.writeString(run.snapshot(100_000).resolve("policy.json"), "{}");
      assertEquals(RunFiles.latestSnapshot(root, "policy.json"), run.snapshot(100_000));
    } finally {
      delete(root);
    }
  }

  private static void delete(Path root) throws IOException {
    try (Stream<Path> files = Files.walk(root)) {
      for (Path file : files.sorted(Comparator.reverseOrder()).toList()) {
        Files.delete(file);
      }
    }
  }
}
