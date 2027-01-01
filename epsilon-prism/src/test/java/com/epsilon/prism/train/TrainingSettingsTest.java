package com.epsilon.prism.train;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertThrows;
import static org.testng.Assert.assertTrue;

import com.epsilon.agent.run.DurableFiles;
import com.epsilon.agent.settings.Layer;
import com.epsilon.agent.settings.Settings;
import com.epsilon.agent.settings.SettingsException;
import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.mahjong.rules.RankUtility;
import com.epsilon.mahjong.rules.RewardUnit;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.model.SmallModel;
import com.epsilon.prism.train.run.StateFile;
import com.epsilon.prism.train.run.TrainingRun;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/** 学習の設定は、ルールとプリセットだけで全て決まり、配点は効用の幅をそろえて使う。 */
public class TrainingSettingsTest {

  static TrainingSettings read(String text) {
    var layer = Layer.parse("test", Layer.Source.FILE, text);
    return Settings.bind(TrainingSettings.class, List.of(layer), TrainingSettings.RULES).value();
  }

  private static TrainingSettings preset(String name) {
    var layer = Layer.resource("prism/presets/" + name + ".toml", "preset " + name);
    return Settings.bind(TrainingSettings.class, List.of(layer), TrainingSettings.RULES).value();
  }

  @Test
  public void theDefaultsLearnTheAverageRank() {
    for (Variant variant : Variant.values()) {
      double[] utilities = read("variant = \"" + variant + "\"").reward().reward().utilities();
      double span = utilities[0] / RankUtility.AVERAGE_RANK.value(variant, 0);
      for (int rank = 0; rank < variant.seats(); rank++) {
        double wanted = RankUtility.AVERAGE_RANK.value(variant, rank) * span;
        assertEquals(utilities[rank], wanted, 1e-12);
      }
    }
  }

  /** 三人打ちは北を抜ける局面が多いので、打牌だけを選ぶ局面と同じ割合で打ち比べる。 */
  @Test
  public void threePlayersSampleTurnsWithANorthLikeDiscards() {
    var three = read("variant = \"TENHOU_3P\"").collect().sampling();
    assertEquals(three.main().other(), three.main().discard());
    assertEquals(three.branch().other(), three.branch().discard());
    var four = read("").collect().sampling();
    assertTrue(four.main().other() < four.main().discard());
    assertTrue(four.branch().other() < four.branch().discard());
  }

  @DataProvider
  public static Object[][] presets() {
    return new Object[][] {
      {"tenhou", RewardUnit.TENHOU_PT, new double[] {90, 45, 0, -135}, 135},
      {"first-place", RewardUnit.POINTS, new double[] {45, 5, -15, -35}, 48},
    };
  }

  @Test(dataProvider = "presets")
  public void thePresetsChooseTheReward(
      String name, RewardUnit unit, double[] centered, double scale) {
    RankReward reward = preset(name).reward().reward();
    assertEquals(reward.unit(), unit);
    assertEquals(reward.scale(), scale, 1e-9);
    for (int rank = 0; rank < centered.length; rank++) {
      assertEquals(reward.ranks().get(rank), centered[rank], 1e-12);
    }
    assertEquals(reward.utilities()[0] - reward.utilities()[3], 5. / 3, 1e-12);
  }

  @DataProvider
  public static Object[][] mistakes() {
    return new Object[][] {
      {"variant = \"TENHOU_3P\"\n[reward]\npoints = [1.5, 0.5, -0.5, -1.5]"},
      {"[reward]\npoints = [0.0, 0.0, 0.0, 0.0]"},
      {"[reward]\npoints = [45.0, 5.0, -15.0, -35.0]"},
      {"[replay]\ncohort = 65537"},
      {"[network]\nffn = 100"},
      {"[network]\nffn = 16384\n[update]\nrows = 4096\nbundle = 4096"},
      {"[network]\nproduct = 16384\n[update]\nrows = 4096\nbundle = 4096"},
      {"[objective]\ntemperature = 1.0e-50"},
      {"[update]\nadam.epsilon = 1.0e-50"},
      {"[collect]\ntables = 10\ngames = 11"},
      {"[machine]\ngpus = [0, 0]"},
      {"[schedule]\nsteps = []"},
      {"[schedule]\nspans = 3"},
    };
  }

  @Test(dataProvider = "mistakes")
  public void mistakesAreRejected(String text) {
    assertThrows(SettingsException.class, () -> read(text));
  }

  /** 効用の絶対値は 1 を超えない。1 位だけが離れた配点では、1 位と最下位の差の方を縮める。 */
  @Test
  public void anUnevenRewardKeepsUtilitiesWithinOne() {
    double[] utilities =
        read("[reward]\nunit = \"POINTS\"\npoints = [1.0, 0.0, 0.0, 0.0]")
            .reward()
            .reward()
            .utilities();
    double[] wanted = {1, -1. / 3, -1. / 3, -1. / 3};
    for (int rank = 0; rank < wanted.length; rank++) {
      assertEquals(utilities[rank], wanted[rank], 1e-12);
    }
  }

  @Test
  public void aTrainingStartsOnlyFromTheSameNetworks() throws IOException {
    Path other = Files.createTempDirectory("prism-start");
    try {
      String four = "start = '" + other + "'\nnetwork.networks = 1";
      String three = "variant = \"TENHOU_3P\"\n" + four;
      assertEquals(problems(four), 1);
      var run = new TrainingRun(other);
      Files.createFile(run.state());
      assertEquals(problems(four), 1);
      new SmallModel(Variant.TENHOU_4P, SmallModel.published(1)).save(run.snapshots().path(0));
      assertEquals(problems(four), 1);
      StateFile.write(run.state(), out -> out.writeInt(0));
      assertEquals(problems(four), 0);
      assertEquals(problems(four + "\nnetwork.depth = 3"), 1);
      assertEquals(problems(three), 1);
      // もう状態を保存した学習は、引き継いだ学習を読まない。
      var next = new TrainingRun(other.resolve("next"));
      assertEquals(read(three).problems(next.directory()).size(), 1);
      Files.createDirectories(next.directory().root());
      Files.createFile(next.state());
      assertEquals(read(three).problems(next.directory()), List.of());
    } finally {
      DurableFiles.delete(other);
    }
  }

  private static int problems(String text) {
    return read(text).problems(null).size();
  }
}
