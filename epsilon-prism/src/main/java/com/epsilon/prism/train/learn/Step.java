package com.epsilon.prism.train.learn;

import java.util.List;

/** 1 本のネットワークが 1 歩で読む入力。作った学習器に 1 回だけ渡す。 */
public final class Step {
  record Part(
      SelectedActions input, EventGroups events, HeadIndex index, int fresh, double finishWeight) {}

  final TrainingInputs owner;
  final List<Part> parts;
  final double finish;
  boolean sent;

  Step(TrainingInputs owner, List<Part> parts, double finish) {
    this.owner = owner;
    this.parts = parts;
    this.finish = finish;
  }
}
