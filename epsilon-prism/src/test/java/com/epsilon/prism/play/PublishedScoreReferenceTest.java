package com.epsilon.prism.play;

import com.epsilon.agent.observe.Observation;
import com.epsilon.prism.kernel.KernelProvider.Backend;
import java.io.IOException;
import java.util.HexFormat;
import java.util.List;
import org.testng.Assert;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/** 配布モデルの専用カーネルの参照スコアを、バックエンドごとのファイルからアーキテクチャごとに読めることと、行と手の数を確かめる。 */
public class PublishedScoreReferenceTest {
  @DataProvider
  public Object[] backends() {
    return Backend.values();
  }

  @Test(dataProvider = "backends")
  public void nativeReferencesMatchEveryPublishedLegalActionCount(Backend backend)
      throws IOException {
    var reference = PublishedScoreReference.load(backend.name());
    for (Object[] models :
        new Object[][] {PublishedModel.fourPlayerModels(), PublishedModel.threePlayerModels()}) {
      for (Object item : models) {
        var model = (PublishedModel) item;
        var rows = PublishedPositions.sample(model.variant());
        var row = new Observation(model.variant());
        Assert.assertEquals(
            reference.getProperty(model.variant() + ".inputs"),
            PublishedPositions.fingerprint(rows));
        for (Backend other : Backend.values()) {
          List<String> keys =
              reference.stringPropertyNames().stream()
                  .filter(name -> name.startsWith(model.directory() + "." + other + "."))
                  .sorted()
                  .toList();
          Assert.assertEquals(keys.isEmpty(), other != backend, backend + " " + keys);
          for (String key : keys) {
            Assert.assertTrue(key.endsWith(".BFLOAT16"), key);
            var scores = reference.getProperty(key).split(";", -1);
            Assert.assertEquals(scores.length, rows.size(), key);
            for (int i = 0; i < rows.size(); i++) {
              var bits = scores[i].trim().split("\\s+");
              Assert.assertEquals(bits.length, row.bind(rows, i).legalActions(), key);
              for (String word : bits) {
                Assert.assertEquals(word.length(), 8, key);
                Assert.assertTrue(
                    Float.isFinite(Float.intBitsToFloat(HexFormat.fromHexDigits(word))), key);
              }
            }
          }
        }
      }
    }
  }
}
