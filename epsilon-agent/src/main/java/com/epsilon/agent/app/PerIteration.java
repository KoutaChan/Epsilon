package com.epsilon.agent.app;

import java.lang.annotation.ElementType;
import java.lang.annotation.Retention;
import java.lang.annotation.RetentionPolicy;
import java.lang.annotation.Target;

/**
 * 反復を段に分けて回すアプリ（{@link Application#runKind} を持つアプリ）だけが受け付ける引数に付ける。ほかのアプリでは使い方に出さず、渡されれば、知らない引数として断る。
 */
@Retention(RetentionPolicy.RUNTIME)
@Target(ElementType.RECORD_COMPONENT)
@interface PerIteration {}
