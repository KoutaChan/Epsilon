import { isFields } from "@epsilon-reviewer/protocol/values";

/** JSON の値が決まった形をしているかを確かめ、同じ値を型を付けて返す。合わなければ ReviewFormatError を投げる。 */
export type Shape<T> = (value: unknown) => T;

/** 解析結果の文書が、決まった形をしていない。 */
export class ReviewFormatError extends Error {
  readonly reason: string;
  /** 合わない値の場所（例: .rounds[0].steps[4].seat）。 */
  readonly position: string;

  constructor(reason: string, position = "") {
    super(position ? `${position.replace(/^\./, "")} ${reason}` : reason);
    this.reason = reason;
    this.position = position;
  }
}

/** @param reason 合わない理由。値の場所の後に続けて読める文にする */
export function fail(reason: string): never {
  throw new ReviewFormatError(reason);
}

/** 値の中の position の所を読む。そこで形が合わなければ、エラーの場所にこの位置を付ける。 */
export function inside<T>(position: string, read: () => T): T {
  try {
    return read();
  } catch (error) {
    if (!(error instanceof ReviewFormatError)) throw error;
    throw new ReviewFormatError(error.reason, position + error.position);
  }
}

/** 決まったフィールドを持つオブジェクト。ほかのフィールドがあっても構わない。 */
export function fields<T extends object>(shapes: {
  readonly [K in keyof T]-?: Shape<T[K]>;
}): Shape<T> {
  const entries = Object.entries(shapes) as [string, Shape<unknown>][];
  return (value) => {
    if (!isFields(value)) fail("must be an object");
    for (const [name, shape] of entries)
      inside(`.${name}`, () => shape(value[name]));
    return value as T;
  };
}

export function list<T>(item: Shape<T>): Shape<readonly T[]> {
  return (value) => {
    if (!Array.isArray(value)) fail("must be a list");
    value.forEach((entry, index) => inside(`[${index}]`, () => item(entry)));
    return value;
  };
}

export function where<T>(
  shape: Shape<T>,
  holds: (value: T) => boolean,
  reason: string,
): Shape<T> {
  return (value) => {
    const read = shape(value);
    return holds(read) ? read : fail(reason);
  };
}

export function optional<T>(shape: Shape<T>): Shape<T | undefined> {
  return (value) => (value === undefined ? undefined : shape(value));
}

export function nullable<T>(shape: Shape<T>): Shape<T | null> {
  return (value) => (value === null ? null : shape(value));
}

export function oneOf<const T>(values: readonly T[]): Shape<T> {
  return (value) =>
    values.find((known) => known === value) ??
    fail(`must be one of ${values.join(", ")}`);
}

export const text: Shape<string> = (value) =>
  typeof value === "string" ? value : fail("must be a string");
export const flag: Shape<boolean> = (value) =>
  typeof value === "boolean" ? value : fail("must be true or false");
export const number: Shape<number> = (value) =>
  Number.isFinite(value) ? (value as number) : fail("must be a finite number");
export const positive = where(
  number,
  (value) => value > 0,
  "must be more than 0",
);
export const integer = where(
  number,
  Number.isSafeInteger,
  "must be an integer",
);
/** 0 以上の整数（個数か、配列の位置）。 */
export const count = where(
  integer,
  (value) => value >= 0,
  "must not be less than 0",
);
