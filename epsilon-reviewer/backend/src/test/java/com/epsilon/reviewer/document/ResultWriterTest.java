package com.epsilon.reviewer.document;

import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.mahjong.rules.RewardUnit;
import com.epsilon.reviewer.review.Candidate;
import com.epsilon.reviewer.review.EvaluatedDecision;
import com.epsilon.reviewer.view.MeldView;
import com.epsilon.reviewer.view.PlayerState;
import com.epsilon.reviewer.view.RiverTile;
import com.epsilon.reviewer.view.Step;
import com.epsilon.reviewer.view.TableView;
import com.epsilon.reviewer.view.WinView;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.List;
import org.testng.Assert;
import org.testng.annotations.Test;

/** 解析結果の文書の形（protocol/result.ts）。保存した文書を読み続けられるように、書いた文字列そのものを確かめる。 */
public class ResultWriterTest {
  private static final PlayerState WAITING =
      new PlayerState(25000, false, List.of("1m", "2m"), null, List.of(), List.of(), 0);
  private static final PlayerState DRAWN =
      new PlayerState(25000, false, List.of("1m", "2m"), "5pr", List.of(), List.of(), 0);
  private static final PlayerState DISCARDED =
      new PlayerState(
          24000,
          true,
          List.of("2m", "5pr"),
          null,
          List.of(new RiverTile("1m", false, true, false)),
          List.of(),
          0);
  private static final PlayerState CALLED =
      new PlayerState(
          26000,
          false,
          List.of(),
          null,
          List.of(),
          List.of(new MeldView("CHI", List.of("1m", "2m", "3m"), 0, 0, -1)),
          0);

  @Test
  public void theDocumentKeepsItsShape() throws IOException {
    var out = new ByteArrayOutputStream();
    var reward = new RankReward(RewardUnit.RANK, 0.5, List.of(0.5, -0.5));
    try (var writer = new ResultWriter(out, ReadDocument.META, reward, 0.002)) {
      writer.startRound(1, 2, 0, table(WAITING, WAITING, 10));
      writer.step(new Step(Step.Kind.TSUMO, 0), table(DRAWN, WAITING, 9));
      writer.decision(
          0,
          new EvaluatedDecision(
              List.of(new Candidate(294, 0, null), new Candidate(226, 0.1f, List.of("1m", "1m"))),
              0));
      writer.step(new Step(Step.Kind.REACH, 0), table(DRAWN, WAITING, 9));
      writer.step(new Step(Step.Kind.DAHAI, 0), table(DISCARDED, WAITING, 9));
      writer.decision(1, new EvaluatedDecision(List.of(new Candidate(370, 0, null)), -1));
      writer.win(
          new WinView(
              1,
              0,
              "1m",
              new WinView.Details(1, 30, 1000, 0, List.of(new WinView.Yaku("TANYAO", 1, 0)), null)),
          table(DISCARDED, CALLED, 9));
      writer.finish();
    }
    Assert.assertEquals(
        out.toString(StandardCharsets.UTF_8),
        """
        {"format":7,"resultId":"00000000-0000-4000-8000-000000000000",
        "createdAt":"2026-11-04T00:00:00Z",
        "model":{"modelId":"test","revision":"r1","displayName":"Test","version":"1",
        "reward":{"unit":"RANK","scale":0.5,"ranks":[0.5,-0.5]}},
        "record":{"source":"mjai","names":["A","B"],"finalScores":[0,0],"roundCount":1},
        "rounds":[{"roundIndex":1,"honba":2,"dealer":0,"firstEvent":0,
        "start":{"players":[
        {"score":25000,"riichi":false,"hand":["1m","2m"],"draw":null,"river":[],"melds":[],"nuki":0},
        {"score":25000,"riichi":false,"hand":["1m","2m"],"draw":null,"river":[],"melds":[],"nuki":0}],
        "dora":["E"],"honba":2,"kyotaku":0,"remaining":10,"activeSeat":0},
        "steps":[{"event":"start_kyoku"},
        {"event":"tsumo","actor":0,"delta":{"players":[{"seat":0,"draw":"5pr"}],"remaining":9}},
        {"seat":0,"candidates":[[294,0.0],[226,0.1,["1m","1m"]]],"chosen":0},
        {"event":"reach","actor":0},
        {"event":"dahai","actor":0,"delta":{"players":[{"seat":0,"score":24000,"riichi":true,
        "hand":[0,2,"2m","5pr"],"draw":null,"river":[0,0,{"tile":"1m","riichi":true}]}]}},
        {"seat":1,"candidates":[[370,0.0]]},
        {"event":"hora","actor":1,"delta":{"players":[{"seat":1,"score":26000,"hand":[0,2],
        "melds":[0,0,{"type":"CHI","tiles":["1m","2m","3m"],"from":0,"calledIndex":0,"addedIndex":-1}]}]},
        "outcome":{"type":"hora","actor":1,"target":0,"winningTile":"1m",
        "details":{"han":1,"fu":30,"points":1000,"yakuman":0,
        "yaku":[{"code":"TANYAO","han":1,"yakuman":0}]}}},
        {"event":"end_game"}]}],"temperature":0.002}
        """
            .replace("\n", ""));
  }

  private static TableView table(PlayerState first, PlayerState second, int remaining) {
    return new TableView(List.of(first, second), List.of("E"), 2, 0, remaining, 0);
  }
}
