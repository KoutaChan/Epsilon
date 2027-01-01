package com.epsilon.prism.app;

import com.epsilon.agent.app.Command;

/** 保存した方策で打つコマンド。学習の設定は読まない。使い方はこの順に表示する。 */
public sealed interface PlayCommand extends Command<Record>
    permits Evaluate, Records, PlayTenhou, PlayRiichi {

  /** 打ち手の指定の書き方。 */
  String PLAYER = "policy or run directory, prism:DIR, nano:DIR, major:DIR, heuristic";
}
