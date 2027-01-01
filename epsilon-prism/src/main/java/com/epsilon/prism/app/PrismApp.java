package com.epsilon.prism.app;

import com.epsilon.agent.app.Application;
import com.epsilon.prism.train.TrainingSettings;
import java.util.List;

/** PRISM のアプリの宣言。 */
public final class PrismApp {

  private PrismApp() {}

  public static Application<TrainingSettings> application() {
    return new Application<>(
        "prism",
        TrainingSettings.class,
        List.of(Train.class, PlayCommand.class),
        TrainingSettings.RULES,
        TrainingSettings::problems,
        null);
  }
}
