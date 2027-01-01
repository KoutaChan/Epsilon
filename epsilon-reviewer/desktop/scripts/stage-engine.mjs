// desktop/engine に、アプリに入れるエンジンを並べ、起動して確かめる。electron-builder が、このフォルダーをそのまま
// resources/engine へ写す。
//
//   node desktop/scripts/stage-engine.mjs --runtime <dir> --jar <file> --models <models.json>
//     [--libtorch <dir>] [--jni <jar>]
//
// --runtime   Windows x64 の Java のランタイム（jlink で作った、bin/java.exe の入ったフォルダー）
// --jar       backend のデスクトップ版の jar（epsilon-reviewer-1.0-SNAPSHOT-desktop.jar）
// --models    入れるモデルを並べた models.json（backend/models.example.json と同じ形）
// --libtorch  libtorch の CPU 版の DLL のフォルダー。省くと DJL のキャッシュの物
// --jni       djl_torch.dll の入った jar。省くと ~/.m2 の物
import { createHash } from "node:crypto";
import {
  cpSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  realpathSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { inflateRawSync } from "node:zlib";
import native from "../native.json" with { type: "json" };
import { Engine } from "../src/engine/engine.ts";
import { engineLaunch } from "../src/engine/launch.ts";

const ENGINE = fileURLToPath(new URL("../engine", import.meta.url));
const JNI_ENTRY = "jnilib/win-x86_64/cpu/djl_torch.dll";

/** 系列ごとの、推論に要るチェックポイントのファイル。学習だけで使うファイルは入れない。 */
const CHECKPOINT_FILES = {
  "epsilon-prism": ["m0/model.json", "m0/weights.bin", "policy.json"],
  "epsilon-nano": ["model.json", "weights.bin"],
  epsilon: ["model.json", "weights.bin"],
};

const jniVersion = `${native.libtorch}-${native.jni}`;
const { values: options } = parseArgs({
  options: {
    runtime: { type: "string" },
    jar: { type: "string" },
    models: { type: "string" },
    libtorch: {
      type: "string",
      default: path.join(
        os.homedir(),
        `.djl.ai/pytorch/${native.libtorch}-cpu-win-x86_64`,
      ),
    },
    jni: {
      type: "string",
      default: path.join(
        os.homedir(),
        `.m2/repository/ai/djl/pytorch/pytorch-jni-cpu-win-x86_64/${jniVersion}`,
        `pytorch-jni-cpu-win-x86_64-${jniVersion}.jar`,
      ),
    },
  },
});
for (const name of ["runtime", "jar", "models"])
  if (options[name] === undefined) throw new Error(`--${name} is required.`);
if (!existsSync(path.join(options.runtime, "bin", "java.exe")))
  throw new Error("--runtime has no bin/java.exe.");
const catalog = JSON.parse(readFileSync(options.models, "utf8"));
const checkpoints = catalog.models.map((model) =>
  path.resolve(path.dirname(options.models), model.checkpoint),
);
if (existsSync(ENGINE)) {
  // 並べる先のフォルダーは始めに消すので、そこに実体のある入力は断る。
  const replaced = realpathSync.native(ENGINE) + path.sep;
  for (const source of [...Object.values(options), ...checkpoints])
    if ((realpathSync.native(source) + path.sep).startsWith(replaced))
      throw new Error(`${source} is inside ${ENGINE}, which is replaced.`);
}

rmSync(ENGINE, { recursive: true, force: true });
cpSync(options.runtime, path.join(ENGINE, "runtime"), { recursive: true });
cpSync(options.jar, path.join(ENGINE, "lib", "epsilon-reviewer.jar"));
stageNative(path.join(ENGINE, "native"));
stageModels(path.join(ENGINE, "models"));
await checkEngine();
console.log(`Staged the engine in ${ENGINE}.`);

/** ネイティブの DLL を、native.json の SHA-256 と同じか確かめて並べる。 */
function stageNative(target) {
  mkdirSync(target);
  for (const [name, expected] of Object.entries(native.sha256)) {
    const bytes =
      name === path.basename(JNI_ENTRY)
        ? readZipEntry(readFileSync(options.jni), JNI_ENTRY)
        : readFileSync(path.join(options.libtorch, name));
    const actual = sha256(bytes);
    if (actual !== expected)
      throw new Error(`${name} does not match native.json: ${actual}.`);
    writeFileSync(path.join(target, name), bytes);
  }
}

/** モデルごとに推論に要るファイルを並べ、それを CPU で使う models.json を書く。 */
function stageModels(target) {
  const models = catalog.models.map((model, index) => {
    const files = CHECKPOINT_FILES[model.series];
    if (files === undefined)
      throw new Error(
        `${model.modelId} has an unknown series: ${model.series}.`,
      );
    const checkpoint = String(index);
    for (const file of files)
      cpSync(
        path.join(checkpoints[index], file),
        path.join(target, checkpoint, file),
      );
    return {
      ...model,
      checkpoint,
      options: { device: "cpu", temperature: model.options?.temperature },
      sha256: checkpointDigest(path.join(target, checkpoint), files),
    };
  });
  writeFileSync(
    path.join(target, "models.json"),
    JSON.stringify({ ...catalog, models }, null, 2) + "\n",
  );
}

/** 並べたエンジンを起動し、models.json を読めて、どのモデルも使えることを確かめる。 */
async function checkEngine() {
  const profile = mkdtempSync(path.join(os.tmpdir(), "epsilon-reviewer-"));
  const engine = new Engine(() =>
    engineLaunch(ENGINE, profile, path.join(profile, "results")),
  );
  try {
    const { models } = await engine.request("models", {});
    for (const { modelId, revision, available } of models)
      if (!available) throw new Error(`${modelId} ${revision} is unavailable.`);
  } catch (error) {
    throw new Error(`The staged engine does not work; see ${profile}.`, {
      cause: error,
    });
  } finally {
    await engine.stop();
  }
  rmSync(profile, { recursive: true, force: true });
}

/** チェックポイントのフォルダーの SHA-256。求め方は Java の CheckpointFiles.sha256 と同じで、files は名前の順。 */
function checkpointDigest(directory, files) {
  return sha256(
    ...files.flatMap((file) => {
      const bytes = readFileSync(path.join(directory, file));
      const size = Buffer.alloc(8);
      size.writeBigUInt64BE(BigInt(bytes.length));
      return [`${file}\0`, size, bytes];
    }),
  );
}

function sha256(...parts) {
  const hash = createHash("sha256");
  for (const part of parts) hash.update(part);
  return hash.digest("hex");
}

/** jar の中の 1 つのファイル。読めるのは ZIP64 でない jar だけ。 */
function readZipEntry(zip, name) {
  const end = zip.lastIndexOf("PK\x05\x06", undefined, "latin1");
  let entry = zip.readUInt32LE(end + 16);
  for (let rest = zip.readUInt16LE(end + 10); rest > 0; rest--) {
    const nameEnd = entry + 46 + zip.readUInt16LE(entry + 28);
    if (zip.toString("utf8", entry + 46, nameEnd) === name) {
      const local = zip.readUInt32LE(entry + 42);
      const start =
        local +
        30 +
        zip.readUInt16LE(local + 26) +
        zip.readUInt16LE(local + 28);
      const bytes = zip.subarray(start, start + zip.readUInt32LE(entry + 20));
      return zip.readUInt16LE(entry + 10) === 0 ? bytes : inflateRawSync(bytes);
    }
    entry =
      nameEnd + zip.readUInt16LE(entry + 30) + zip.readUInt16LE(entry + 32);
  }
  throw new Error(`${name} is not in the JNI jar.`);
}
