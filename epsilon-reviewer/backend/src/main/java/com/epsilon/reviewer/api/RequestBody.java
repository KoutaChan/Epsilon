package com.epsilon.reviewer.api;

/** リクエストの本文（protocol/commands.ts の RequestBody）。 */
public enum RequestBody {
  /** 本文なし。リクエストのフィールドは HTTP のパスにあるものだけ。 */
  NONE,
  /** パスにあるフィールドを除いた、残りのフィールドの JSON。 */
  JSON,
  /** 牌譜のバイト列。 */
  BINARY
}
