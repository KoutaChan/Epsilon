import {
  FRAME_BODY_LIMIT,
  FRAME_HEADER_LIMIT,
} from "@epsilon-reviewer/protocol/stdio";

const LENGTH_BYTES = 4;
const UTF8 = new TextDecoder();

/** protocol/stdio.ts のフレーム。本文が無ければ、body は長さ 0。 */
export interface Frame {
  readonly header: unknown;
  readonly body: ArrayBuffer;
}

/**
 * フレームを、書き出す順に並べたバイト列にする。本文はコピーしない。空の本文は並べない。パイプに長さ 0 で書くと、読む側の
 * Java には入力の終わりに見える。
 *
 * @throws RangeError ヘッダーか本文が上限を超えるとき
 */
export function encodeFrame(
  header: object,
  body = new ArrayBuffer(0),
): Uint8Array[] {
  const json = Buffer.from(JSON.stringify(header));
  const head = Buffer.concat([
    encodeLength(json.length, FRAME_HEADER_LIMIT),
    json,
    encodeLength(body.byteLength, FRAME_BODY_LIMIT),
  ]);
  return body.byteLength > 0 ? [head, new Uint8Array(body)] : [head];
}

/**
 * ストリームのフレームを順に読む。フレームの切れ目でストリームが終われば、そこで終わる。
 *
 * @throws Error フレームの途中で終わったか、長さが上限を超えたか、ヘッダーが JSON でないとき。この先のフレームは読めない
 */
export async function* readFrames(
  stream: AsyncIterable<Uint8Array>,
): AsyncGenerator<Frame> {
  const bytes = new ByteReader(stream);
  while (!(await bytes.ended())) {
    const header = await readPart(bytes, FRAME_HEADER_LIMIT);
    const body = await readPart(bytes, FRAME_BODY_LIMIT);
    yield { header: JSON.parse(UTF8.decode(header)), body: body.buffer };
  }
}

function encodeLength(length: number, limit: number): Buffer {
  checkLength(length, limit);
  const bytes = Buffer.alloc(LENGTH_BYTES);
  bytes.writeUInt32BE(length);
  return bytes;
}

async function readPart(
  bytes: ByteReader,
  limit: number,
): Promise<Uint8Array<ArrayBuffer>> {
  const length = new DataView(
    (await bytes.read(LENGTH_BYTES)).buffer,
  ).getUint32(0);
  checkLength(length, limit);
  return bytes.read(length);
}

function checkLength(length: number, limit: number): void {
  if (length > limit)
    throw new RangeError(
      `A frame part of ${length} bytes exceeds ${limit} bytes.`,
    );
}

/** ストリームを、チャンクの切れ目に関わらず、決まったバイト数ずつ読む。 */
class ByteReader {
  readonly #chunks: AsyncIterator<Uint8Array>;
  /** 受け取ったチャンクの、まだ読んでいない部分。 */
  #rest: Uint8Array = new Uint8Array();

  constructor(stream: AsyncIterable<Uint8Array>) {
    this.#chunks = stream[Symbol.asyncIterator]();
  }

  /** 残りが無く、ストリームも終わったか。残りが無ければ、次のチャンクが来るまで待つ。 */
  async ended(): Promise<boolean> {
    while (this.#rest.length === 0) {
      const { done, value } = await this.#chunks.next();
      if (done) return true;
      this.#rest = value;
    }
    return false;
  }

  /** 次の size バイトを、ちょうどその大きさのバッファに読む。 */
  async read(size: number): Promise<Uint8Array<ArrayBuffer>> {
    const bytes = new Uint8Array(size);
    for (let filled = 0; filled < size; ) {
      if (await this.ended())
        throw new Error("The stream ended inside a frame.");
      const part = this.#rest.subarray(0, size - filled);
      bytes.set(part, filled);
      filled += part.length;
      this.#rest = this.#rest.subarray(part.length);
    }
    return bytes;
  }
}
