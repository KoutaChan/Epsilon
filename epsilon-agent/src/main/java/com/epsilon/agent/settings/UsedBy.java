package com.epsilon.agent.settings;

import java.lang.annotation.ElementType;
import java.lang.annotation.Retention;
import java.lang.annotation.RetentionPolicy;
import java.lang.annotation.Target;

/**
 * 名前をキーにしたテーブルの項目の record に付け、項目が使われることを表すキーを示す。保存した設定の行に、使われず、この record として読めない項目があれば、
 * その項目だけを読み飛ばす。
 */
@Retention(RetentionPolicy.RUNTIME)
@Target(ElementType.TYPE)
public @interface UsedBy {

  /** 項目を定期的に使う間隔のキー。0 なら定期的には使わない。 */
  String interval();

  /** 使う項目の名前を、ほかの項目に書くキー。 */
  String caller();
}
