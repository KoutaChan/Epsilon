package com.epsilon.prism.core;

import static org.testng.Assert.assertEquals;

import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.Scenes;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.prism.input.PlayedScene;
import org.testng.annotations.Test;

public class GreedyTest {

  @Test
  public void theFirstMaximumWinsTies() {
    assertEquals(Greedy.argmax(new float[] {-3f, -1f, -2f, -1f}), 1);
    assertEquals(Greedy.argmax(new float[] {0f, 0f}), 0);
    assertEquals(Greedy.argmax(new float[] {0f, 1f, 2f}), 2);
  }

  @Test
  public void tsumogiriPreservesTheTileColorAndTheRiichiDeclaration() {
    for (Variant variant : Variant.values()) {
      var wall = Scenes.first(variant).hand(0, "123p456s789s05p23p").draws("5p");
      Observation o = PlayedScene.start(wall).observation(0);
      for (boolean riichi : new boolean[] {false, true}) {
        int hand = index(o, Action.discard(Tiles.P5, false, false, riichi));
        int drawn = index(o, Action.discard(Tiles.P5, false, true, riichi));
        int red = index(o, Action.discard(Tiles.P5, true, false, riichi));
        assertEquals(Greedy.tsumogiri(o, hand), drawn);
        assertEquals(Greedy.tsumogiri(o, drawn), drawn);
        assertEquals(Greedy.tsumogiri(o, red), red);
      }
      int other = index(o, Action.discard(Tiles.P1, false, false, false));
      assertEquals(Greedy.tsumogiri(o, other), other);
    }
  }

  @Test
  public void drawingARedFiveDoesNotReplaceAnOrdinaryFive() {
    for (Variant variant : Variant.values()) {
      var wall = Scenes.first(variant).hand(0, "123p456s789s55p23p").draws("0p");
      Observation o = PlayedScene.start(wall).observation(0);
      for (int action = 0; action < o.legalActions(); action++) {
        assertEquals(Greedy.tsumogiri(o, action), action, o.action(action).toString());
      }
    }
  }

  private static int index(Observation o, int code) {
    for (int action = 0; action < o.legalActions(); action++) {
      if (o.action(action).code() == code) return action;
    }
    throw new AssertionError("No legal " + Action.of(code));
  }
}
