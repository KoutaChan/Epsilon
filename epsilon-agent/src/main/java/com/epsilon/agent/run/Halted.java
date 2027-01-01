package com.epsilon.agent.run;

/** 段の途中のセーフポイントで停止が決まった。完了マーカーを置かずに段を抜け、{@link Pipeline} が反復を止める。 */
public final class Halted extends Exception {

  private final Halt halt;

  public Halted(Halt halt) {
    super(halt.reason(), null, false, false);
    this.halt = halt;
  }

  public Halt halt() {
    return halt;
  }
}
