package com.epsilon.prism.play;

import static org.testng.Assert.assertTrue;

import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.model.PrismShape;
import java.nio.file.Files;
import java.nio.file.Path;
import org.testng.SkipException;

/** CPU の参照値がある配布モデル。 */
record PublishedModel(String directory, Variant variant, PrismShape shape) {
  private static final String ROOT_PROPERTY = "prism.publishedModels";
  private static final String ROOT_ENV = "PRISM_PUBLISHED_MODELS";

  Path snapshot() {
    String root = System.getProperty(ROOT_PROPERTY);
    if (root == null || root.isBlank()) root = System.getenv(ROOT_ENV);
    if (root == null || root.isBlank()) {
      throw new SkipException("Set -D" + ROOT_PROPERTY + " or " + ROOT_ENV);
    }
    Path snapshot = Path.of(root).resolve(directory);
    assertTrue(Files.isDirectory(snapshot), "Missing published model " + snapshot);
    return snapshot;
  }
}
