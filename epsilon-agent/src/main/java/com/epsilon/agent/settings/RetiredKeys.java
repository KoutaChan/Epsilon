package com.epsilon.agent.settings;

import java.lang.annotation.ElementType;
import java.lang.annotation.Retention;
import java.lang.annotation.RetentionPolicy;
import java.lang.annotation.Target;

/** 設定の record から除いた直下のキー。設定ファイルや引数ではどのキーも受け付けない。 */
@Retention(RetentionPolicy.RUNTIME)
@Target(ElementType.TYPE)
public @interface RetiredKeys {

  /** 保存した設定の行では、値を子ごと読み飛ばしてよいキー。 */
  String[] value();

  /** 設定の行に残っていたら、その機能を使う run として再開を断るキー。 */
  String[] unsupported() default {};
}
