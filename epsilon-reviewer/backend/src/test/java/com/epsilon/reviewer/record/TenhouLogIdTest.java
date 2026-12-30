package com.epsilon.reviewer.record;

import com.epsilon.reviewer.TestReviewer;
import com.epsilon.reviewer.error.ErrorCode;
import org.testng.Assert;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

public class TenhouLogIdTest {
  private static final String ID = "2026091512gm-0089-0000-1a2b3c4d";

  @DataProvider
  public Object[][] urls() {
    return new Object[][] {
      {"https://tenhou.net/0/?log=" + ID + "&tw=1", ID},
      {"http://www.tenhou.net/3/?log=other&log=" + ID, ID},
      {"https://TENHOU.net/0/log/?" + ID, ID},
      {
        "https://tenhou.net/0/?log=2012060420gm-0009-10011-acfd4b57",
        "2012060420gm-0009-10011-acfd4b57"
      },
      {
        "https://tenhou.net/0/?log=2026091512gm-0089-0000-x0123456789ab",
        "2026091512gm-0089-0000-60649837"
      },
      {
        "https://tenhou.net/0/?log=2011033107gm-0089-0000-xdee083a035b1",
        "2011033107gm-0089-0000-8afe0a3f"
      },
      {
        "https://tenhou.net/0/?log=2010041111gm-0009-0000-x2f8a1ef6c2d0",
        "2010041111gm-0009-0000-670447b1"
      }
    };
  }

  /** 末尾が x の id（自分の対局）は、牌譜を取るときの id に直す。直し方は対局の日時で変わる。 */
  @Test(dataProvider = "urls")
  public void aTenhouUrlGivesTheIdToDownload(String url, String id) {
    Assert.assertEquals(TenhouLogId.parse(url).value(), id);
  }

  @DataProvider
  public Object[][] refused() {
    return new Object[][] {
      {"https://game.mahjongsoul.com/?paipu=x", ErrorCode.UNSUPPORTED_URL},
      {"https://tenhou.net.example/0/?log=" + ID, ErrorCode.UNSUPPORTED_URL},
      {"http://[bad", ErrorCode.INVALID_URL},
      {"tenhou.net/0/?log=" + ID, ErrorCode.INVALID_URL},
      {"ftp://tenhou.net/0/?log=" + ID, ErrorCode.INVALID_URL},
      {"https://tenhou.net:8443/0/?log=" + ID, ErrorCode.INVALID_URL},
      {"https://user@tenhou.net/0/?log=" + ID, ErrorCode.INVALID_URL},
      {"https://tenhou.net/0/?log=" + ID.substring(1), ErrorCode.INVALID_URL},
      {"https://tenhou.net/0/?log=" + ID + "0", ErrorCode.INVALID_URL},
      {"https://tenhou.net/0/?log=%ZZ", ErrorCode.INVALID_URL},
      {"https://tenhou.net/0/", ErrorCode.INVALID_URL}
    };
  }

  @Test(dataProvider = "refused")
  public void otherUrlsAreRefused(String url, ErrorCode code) {
    TestReviewer.refused(code, () -> TenhouLogId.parse(url));
  }
}
