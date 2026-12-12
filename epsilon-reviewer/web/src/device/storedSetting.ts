/** この端末に残す設定 1 つの読み書き。 */
export interface StoredSetting {
  /** 残した値を返す。残していないとき、ストレージを使えないときは null。 */
  read(): string | null;
  /** 値を残す。null を渡すと消す。ストレージを使えないときは何もしない。 */
  write(value: string | null): void;
}

/**
 * localStorage のキー 1 つを、端末に残す設定として扱う。ストレージを使えないウィンドウ（プライベートウィンドウ
 * など）でも例外を出さないので、呼び出し側は既定の値で動ける。
 */
export function storedSetting(key: string): StoredSetting {
  return {
    read() {
      try {
        return localStorage.getItem(key);
      } catch {
        return null;
      }
    },
    write(value) {
      try {
        if (value === null) localStorage.removeItem(key);
        else localStorage.setItem(key, value);
      } catch {
        // 残せなくても、今の画面の設定は呼び出し側が切り替える。
      }
    },
  };
}
