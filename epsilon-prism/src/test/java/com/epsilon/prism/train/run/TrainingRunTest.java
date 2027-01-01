package com.epsilon.prism.train.run;

import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertTrue;

import com.epsilon.agent.run.DurableFiles;
import com.epsilon.base.io.AtomicFiles;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.testng.annotations.Test;

/** 起動時に、終了した書き手の未確定のファイルだけを片付ける。 */
public class TrainingRunTest {

  @Test
  public void startupRemovesOnlyTemporaryFilesOfExitedWriters() throws IOException {
    Path root = Files.createTempDirectory("training-run");
    try {
      var run = new TrainingRun(root);
      run.create();
      long unused = Integer.MAX_VALUE;
      while (ProcessHandle.of(unused).isPresent()) unused--;
      for (Path target :
          List.of(
              run.comparisons().next(0, 0, 0),
              run.games().next(1, 2, 3),
              run.directory().state(),
              run.directory().status())) {
        Files.createFile(target);
        Path live = AtomicFiles.createTemporary(target);
        Path abandoned =
            target.resolveSibling("." + target.getFileName() + ".p" + unused + ".1.tmp");
        Files.createFile(abandoned);
        Path unknown = Files.createFile(target.resolveSibling(target.getFileName() + ".part"));
        Path unrelated = Files.createFile(target.resolveSibling(".other.p" + unused + ".1.tmp"));
        run.create();
        assertFalse(Files.exists(abandoned));
        assertTrue(Files.exists(target));
        assertTrue(Files.exists(live));
        assertTrue(Files.exists(unknown));
        assertTrue(Files.exists(unrelated));
        Files.delete(unrelated);
      }
    } finally {
      DurableFiles.delete(root);
    }
  }
}
