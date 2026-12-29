package com.epsilon.reviewer.model;

import com.epsilon.mahjong.rules.RankReward;

/**
 * カタログに載せるモデル 1 つ。使えない理由はログに残し、画面には送らない。
 *
 * @param seats モデルが読む牌譜の人数（4 か 3）
 * @param reward モデルが学んだ最終順位の報酬。モデルが報酬を示していなければ null で、JSON には書かない
 */
public record CatalogModel(
    String modelId,
    String revision,
    String displayName,
    String version,
    int seats,
    boolean available,
    RankReward reward) {}
