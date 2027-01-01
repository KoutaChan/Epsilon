package com.epsilon.grp.train;

import org.testng.Assert;
import org.testng.annotations.Test;

/** 半荘 ID のハッシュで分けたときの割合を確かめる。 */
public class GrpSliceTest {

  private static final int GAMES = 200_000;

  @Test
  public void stoppingGamesTakeTheirShare() {
    int stop = 0;
    for (long gameId = 0; gameId < GAMES; gameId++) {
      stop += GrpSlice.of(gameId) == GrpSlice.STOP ? 1 : 0;
    }
    Assert.assertEquals(stop / (double) GAMES, 1.0 / 16, 0.002);
  }
}
