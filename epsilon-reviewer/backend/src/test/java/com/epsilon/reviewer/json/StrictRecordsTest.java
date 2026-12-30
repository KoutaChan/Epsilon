package com.epsilon.reviewer.json;

import com.epsilon.reviewer.TestReviewer;
import com.epsilon.reviewer.error.ErrorCode;
import com.google.gson.JsonObject;
import java.nio.charset.StandardCharsets;
import java.util.List;
import org.testng.Assert;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/** 要求の JSON の読み取り。形の違いは、フィールドのパスを付けて断る。 */
public class StrictRecordsTest {
  record Item(int index, String tile) {}

  record Sample(
      String name,
      int count,
      boolean flag,
      Integer maybe,
      List<Integer> numbers,
      List<Item> items) {}

  @Test
  public void everyKindOfFieldIsRead() {
    Assert.assertEquals(
        read(
            """
            {"name":"a","count":2.0,"flag":true,"maybe":3,"numbers":[1,2],
             "items":[{"index":0,"tile":"5mr"}]}
            """),
        new Sample("a", 2, true, 3, List.of(1, 2), List.of(new Item(0, "5mr"))));
    Assert.assertEquals(
        read("{\"name\":\"a\",\"count\":1,\"flag\":false,\"maybe\":null}"),
        new Sample("a", 1, false, null, null, null));
  }

  @DataProvider
  public Object[][] malformed() {
    return new Object[][] {
      {"'extra':1", "The request has an unknown field: extra."},
      {"'name':null", "name is required."},
      {"'name':5", "name must be a string."},
      {"'count':'1'", "count must be an integer."},
      {"'count':1.5", "count must be an integer."},
      {"'count':1e10", "count must be an integer."},
      {"'flag':1", "flag must be a boolean."},
      {"'numbers':{}", "numbers must be an array."},
      {"'numbers':[1,null]", "numbers[1] is required."},
      {"'items':[1]", "items[0] must be an object."},
      {"'items':[{'index':0}]", "items[0].tile is required."},
      {"'items':[{'index':0,'tile':'E','x':1}]", "items[0] has an unknown field: x."}
    };
  }

  /** @param field 正しい要求に上書きするフィールド */
  @Test(dataProvider = "malformed")
  public void aMalformedFieldIsNamed(String field, String message) {
    JsonObject request = TestReviewer.json("{'name':'a','count':1,'flag':true}");
    TestReviewer.json("{" + field + "}")
        .entrySet()
        .forEach(e -> request.add(e.getKey(), e.getValue()));
    Assert.assertEquals(
        TestReviewer.refused(
                ErrorCode.INVALID_REQUEST, () -> StrictRecords.read(request, Sample.class))
            .getMessage(),
        message);
  }

  @Test
  public void onlyOneStrictObjectIsJson() {
    for (String text : List.of("{} {}", "[1]", "{'a':1}", "{a:1}", "{\"a\":1,}", "", "nul"))
      TestReviewer.refused(ErrorCode.INVALID_REQUEST, () -> object(text, 100));
    TestReviewer.refused(ErrorCode.INVALID_REQUEST, () -> object("{\"a\":1}", 6));
    Assert.assertEquals(object(" {\"a\":1} ", 100).get("a").getAsInt(), 1);
  }

  private static JsonObject object(String text, int limit) {
    return Json.readObject(text.getBytes(StandardCharsets.UTF_8), limit);
  }

  private static Sample read(String text) {
    return StrictRecords.read(object(text, 1000), Sample.class);
  }
}
