package com.epsilon.reviewer.api;

import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.action.ActionSection;
import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.mahjong.rules.RewardUnit;
import com.epsilon.reviewer.analysis.JobSnapshot;
import com.epsilon.reviewer.analysis.JobStatus;
import com.epsilon.reviewer.document.ModelInfo;
import com.epsilon.reviewer.document.RecordSummary;
import com.epsilon.reviewer.document.ResultWriter;
import com.epsilon.reviewer.error.ErrorBody;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.json.Json;
import com.epsilon.reviewer.model.CatalogView;
import com.epsilon.reviewer.model.ModelKey;
import com.epsilon.reviewer.record.ImportedRecord;
import com.epsilon.reviewer.record.RecordImporter;
import com.epsilon.reviewer.scenario.ScenarioEdits;
import com.epsilon.reviewer.scenario.ScenarioQuery;
import com.epsilon.reviewer.scenario.ScenarioWarning;
import com.epsilon.reviewer.view.MeldView;
import com.epsilon.reviewer.view.PlayerState;
import com.epsilon.reviewer.view.RiverTile;
import com.epsilon.reviewer.view.Step;
import com.epsilon.reviewer.view.TableView;
import com.epsilon.reviewer.view.WinView;
import com.google.gson.JsonElement;
import com.google.gson.JsonNull;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.function.Function;
import java.util.regex.MatchResult;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.testng.Assert;
import org.testng.annotations.BeforeClass;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/** protocol/ の TypeScript の表と型が、Java の操作・enum・record と、並びの順まで同じ内容かを確かめる。 */
public class ProtocolContractTest {
  private static final List<Operation<?>> OPERATIONS =
      new Operations(null, null, null, null, null, null).all();

  /** protocol/ の全てのファイルをつなげたもの。 */
  private String protocol;

  @BeforeClass
  public void read() throws IOException {
    var text = new StringBuilder();
    try (Stream<Path> files = Files.list(Path.of("..", "protocol"))) {
      for (Path file : files.filter(it -> it.toString().endsWith(".ts")).toList())
        text.append(Files.readString(file).replace("\r\n", "\n"));
    }
    protocol = text.toString();
  }

  @Test
  public void commandsAreTheOperations() {
    var expected = new JsonObject();
    for (Operation<?> operation : OPERATIONS) {
      var spec = new JsonObject();
      spec.add("http", http(operation.route()));
      spec.addProperty("stdio", operation.stdio());
      spec.addProperty("request", lower(operation.requestBody().name()));
      spec.addProperty("response", lower(operation.replyType().getSimpleName()));
      expected.add(operation.name(), spec);
    }
    JsonObject commands = constant("COMMANDS").getAsJsonObject();
    for (JsonElement command : commands.asMap().values())
      command.getAsJsonObject().remove("renderer");
    Assert.assertEquals(commands.toString(), expected.toString());
  }

  private static JsonElement http(Operation.Route route) {
    if (route == null) return JsonNull.INSTANCE;
    var http = new JsonObject();
    http.addProperty("method", route.method());
    http.addProperty("path", route.path());
    http.addProperty("audience", lower(route.audience().name()));
    return http;
  }

  @Test
  public void requestTypesAreTheRequestRecords() {
    List<MatchResult> types =
        Pattern.compile("(?m)^  (\\w+): \\{ request: (\\w+); response: \\w+ \\};$")
            .matcher(protocol)
            .results()
            .toList();
    Assert.assertEquals(
        types.stream().map(type -> type.group(1)).toList(),
        OPERATIONS.stream().map(Operation::name).toList());
    for (int i = 0; i < types.size(); i++) {
      String request = types.get(i).group(2);
      Assert.assertEquals(
          request.equals("NoFields") ? List.of() : fields(request),
          components(OPERATIONS.get(i).requestType()),
          request);
    }
  }

  @DataProvider
  public Object[][] types() {
    return new Object[][] {
      {"ErrorBody", ErrorBody.class},
      {"ModelKey", ModelKey.class},
      {"ModelInfo", ModelInfo.class},
      {"RankReward", RankReward.class},
      {"CatalogModel", CatalogView.Model.class},
      {"ModelCatalog", CatalogView.class},
      {"RecordSummary", RecordSummary.class},
      {"ImportedRecord", ImportedRecord.class},
      {"HistoryList", Operations.History.class},
      {"HistoryEntry", Operations.History.Entry.class},
      {"JobSnapshot", JobSnapshot.class},
      {"ShareLink", Operations.ShareLink.class},
      {"TableState", TableView.class},
      {"PlayerState", PlayerState.class},
      {"RiverTile", RiverTile.class},
      {"Meld", MeldView.class},
      {"WinDetails", WinView.Details.class},
      {"Yaku", WinView.Yaku.class},
      {"ScenarioQuery", ScenarioQuery.class},
      {"ScenarioEdits", ScenarioEdits.class},
      {"RiverEdit", ScenarioEdits.River.class},
      {"DoraEdit", ScenarioEdits.Dora.class},
      {"HandEdit", ScenarioEdits.Hand.class},
      {"ScenarioWarning", ScenarioWarning.class}
    };
  }

  @Test(dataProvider = "types")
  public void interfacesHaveTheFieldsOfTheRecords(String type, Class<? extends Record> record) {
    Assert.assertEquals(fields(type), components(record));
  }

  @DataProvider
  public Object[][] lists() {
    return new Object[][] {
      {"SERVER_ERROR_CODES", names(ErrorCode.values(), ErrorCode::code)},
      {"REWARD_UNITS", names(RewardUnit.values(), Enum::name)},
      {"JOB_STATUSES", names(JobStatus.values(), ProtocolContractTest::json)},
      {"EVENT_KINDS", names(Step.Kind.values(), Step.Kind::wireName)},
      {"SCENARIO_WARNING_KINDS", names(ScenarioWarning.Kind.values(), ProtocolContractTest::json)},
      {"FURITEN_KINDS", names(ScenarioWarning.Furiten.values(), ProtocolContractTest::json)}
    };
  }

  @Test(dataProvider = "lists")
  public void listsAreTheEnums(String name, List<String> values) {
    Assert.assertEquals(
        constant(name).getAsJsonArray().asList().stream().map(JsonElement::getAsString).toList(),
        values);
  }

  @Test
  public void actionTypesStartAtTheSameNumbers() {
    var expected = new JsonObject();
    for (Action.Type type : Action.Type.values())
      expected.addProperty(
          type.name(),
          Arrays.stream(ActionSection.values())
              .filter(section -> section.type() == type)
              .mapToInt(ActionSection::start)
              .min()
              .orElseThrow());
    Assert.assertEquals(constant("FIRST_ACTION_ID").toString(), expected.toString());
  }

  @Test
  public void theFormatAndTheSizeLimitAreTheSame() {
    Assert.assertEquals(product("RESULT_FORMAT"), ResultWriter.FORMAT);
    Assert.assertEquals(product("RECORD_SIZE_LIMIT"), RecordImporter.RECORD_LIMIT);
  }

  /** {@code const 名前 = … as const} の値を JSON として読む。 */
  private JsonElement constant(String name) {
    String literal = find("(?s)const " + name + " = (.*?) as const").group(1);
    return JsonParser.parseString(literal.replaceAll(",(\\s*[}\\]])", "$1"));
  }

  /** {@code const 名前 = 数 * 数 …;} の値。 */
  private int product(String name) {
    return Pattern.compile("\\d+")
        .matcher(find("const " + name + " = ([\\d *]+);").group(1))
        .results()
        .mapToInt(number -> Integer.parseInt(number.group()))
        .reduce(1, Math::multiplyExact);
  }

  /** interface のフィールドの名前。extends した interface のフィールドが先に並ぶ。 */
  private List<String> fields(String type) {
    Matcher declaration =
        find("(?s)export interface " + type + "(?: extends ([\\w, ]+?))? \\{(\\}|.*?\\n\\})");
    Stream<String> parents =
        declaration.group(1) == null ? Stream.empty() : Stream.of(declaration.group(1).split(", "));
    Stream<String> own =
        Pattern.compile("(?m)^  (\\w+)\\??:")
            .matcher(declaration.group(2))
            .results()
            .map(field -> field.group(1));
    return Stream.concat(parents.flatMap(parent -> fields(parent).stream()), own).toList();
  }

  private Matcher find(String pattern) {
    Matcher matcher = Pattern.compile(pattern).matcher(protocol);
    Assert.assertTrue(matcher.find(), pattern);
    return matcher;
  }

  private static List<String> components(Class<? extends Record> type) {
    return Arrays.stream(type.getRecordComponents()).map(field -> field.getName()).toList();
  }

  private static <T> List<String> names(T[] values, Function<T, String> name) {
    return Arrays.stream(values).map(name).toList();
  }

  private static String json(Enum<?> value) {
    return Json.GSON.toJsonTree(value).getAsString();
  }

  private static String lower(String name) {
    return name.toLowerCase(Locale.ROOT);
  }
}
