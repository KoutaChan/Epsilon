package com.epsilon.reviewer.record;

import com.epsilon.mahjong.rules.Variant;
import com.epsilon.reviewer.TestFolder;
import com.epsilon.reviewer.TestRecords;
import com.epsilon.reviewer.TestReviewer;
import com.epsilon.reviewer.error.ErrorCode;
import java.nio.file.Path;
import org.testng.Assert;
import org.testng.annotations.AfterClass;
import org.testng.annotations.BeforeClass;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

public class RecordImporterTest {
  private TestFolder folder;
  private RecordImporter importer;

  @BeforeClass
  public void create() {
    folder = TestFolder.create();
    importer = new RecordImporter(new PreparedRecords(), new TenhouFetcher());
  }

  @AfterClass(alwaysRun = true)
  public void delete() {
    folder.close();
  }

  @Test
  public void aFileIsImportedLikeItsBytes() {
    byte[] record = TestRecords.played(Variant.TENHOU_3P, 0);
    Assert.assertEquals(
        importer.file(TestReviewer.OWNER, folder.write("game.mjlog", record)).record(),
        importer.bytes(TestReviewer.OWNER, record).record());
  }

  @DataProvider
  public Object[][] refused() {
    return new Object[][] {
      {Path.of("game.mjlog"), ErrorCode.INVALID_REQUEST},
      {folder.path().resolve("missing"), ErrorCode.INVALID_REQUEST},
      {folder.path(), ErrorCode.INVALID_REQUEST},
      {folder.write("text", "nothing"), ErrorCode.INVALID_RECORD},
      {folder.write("large", new byte[RecordImporter.RECORD_LIMIT + 1]), ErrorCode.RECORD_TOO_LARGE}
    };
  }

  @Test(dataProvider = "refused")
  public void otherFilesAreRefused(Path file, ErrorCode code) {
    TestReviewer.refused(code, () -> importer.file(TestReviewer.OWNER, file));
  }
}
