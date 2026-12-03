package com.epsilon.prism.model;

import java.util.ArrayList;
import java.util.Arrays;
import org.testng.annotations.DataProvider;

/** 形・保存形式・順伝播の契約を CPU で確かめるための形と期待値。 */
public final class ModelShapes {
  private ModelShapes() {}

  @DataProvider
  public static Object[][] boardArms() {
    return new Object[][] {{new PrismShape.V4()}};
  }

  @DataProvider
  public static Object[][] savedShapes() {
    var cases = new ArrayList<>(Arrays.asList(smallShapes()));
    cases.add(new Object[] {new PrismShape.V4()});
    return cases.toArray(Object[][]::new);
  }

  @DataProvider
  public static Object[][] smallShapes() {
    return new Object[][] {
      {Batches.small(2)}, {Batches.small(3)}, {new PrismShape.V3(64, 128, 64, 128, 256, 128, true)}
    };
  }
}
