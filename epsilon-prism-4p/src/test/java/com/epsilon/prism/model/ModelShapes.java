package com.epsilon.prism.model;

import java.util.ArrayList;
import java.util.Arrays;
import org.testng.annotations.DataProvider;

/** 形・保存形式・順伝播の契約を CPU で確かめるための形と期待値。 */
public final class ModelShapes {
  private ModelShapes() {}

  /** V4 の、幹の深さを 3 にした形。 */
  public static final PrismShape DEEP_BOARD =
      new PrismShape.V4(PrismShape.V4.HIDDEN, 3, PrismShape.V4.FFN, PrismShape.V4.FFN);

  /** V4 の、隠れ状態の幅を 384 にした形（{@link ShapeArm#V4_H384}）。 */
  public static final PrismShape WIDE_BOARD = ShapeArm.V4_H384.shape();

  /** V4 の、隠れ状態の幅を 512、FFN の幅を 2048 にした形（{@link ShapeArm#V4_H512}）。 */
  public static final PrismShape LARGE_BOARD = ShapeArm.V4_H512.shape();

  @DataProvider
  public static Object[][] boardArms() {
    return new Object[][] {{new PrismShape.V4()}, {DEEP_BOARD}, {WIDE_BOARD}};
  }

  @DataProvider
  public static Object[][] savedShapes() {
    var cases = new ArrayList<>(Arrays.asList(smallShapes()));
    cases.add(new Object[] {new PrismShape.V4()});
    cases.add(new Object[] {DEEP_BOARD});
    cases.add(new Object[] {WIDE_BOARD});
    cases.add(new Object[] {LARGE_BOARD});
    return cases.toArray(Object[][]::new);
  }

  @DataProvider
  public static Object[][] smallShapes() {
    return new Object[][] {
      {Batches.small(2)}, {Batches.small(3)}, {new PrismShape.V3(64, 128, 64, 128, 256, 128, true)}
    };
  }
}
