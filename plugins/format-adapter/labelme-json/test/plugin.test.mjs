import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import readline from "node:readline";
import { Readable } from "node:stream";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  ADAPTER_VERSION,
  FILE_CHUNK_BYTES,
  FORMAT_ID,
  PROTOCOL_VERSION,
  streamLabelMeDocuments,
} from "../src/converter.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PLUGIN_DIR = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(PLUGIN_DIR, "../../..");
const MAIN_PATH = path.join(PLUGIN_DIR, "src/main.mjs");
const MAX_LINE_BYTES = 4 * 1024 * 1024;

function runPluginSubprocess(frames, { env = {}, closeStdin = true } = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [MAIN_PATH], {
      cwd: PLUGIN_DIR,
      env: { ...process.env, YOAO_FORMAT_PACKAGE_DIR: PLUGIN_DIR, ...env },
      stdio: ["pipe", "pipe", "pipe"],
    });

    const stdoutFrames = [];
    let maxLineBytes = 0;
    let stderr = "";

    child.stderr.setEncoding("utf8");
    child.stderr.on("data", (chunk) => {
      stderr += chunk;
    });

    const rl = readline.createInterface({
      input: child.stdout,
      crlfDelay: Infinity,
    });
    rl.on("line", (line) => {
      if (!line.trim()) {
        return;
      }
      const lineBytes = Buffer.byteLength(line, "utf8");
      if (lineBytes > maxLineBytes) {
        maxLineBytes = lineBytes;
      }
      stdoutFrames.push(JSON.parse(line));
    });

    child.on("error", reject);
    child.on("close", (code, signal) => {
      rl.close();
      resolve({ code, signal, frames: stdoutFrames, stderr, maxLineBytes });
    });

    (async () => {
      for (const frame of frames) {
        const line = `${JSON.stringify(frame)}\n`;
        if (!child.stdin.write(line)) {
          await new Promise((res) => child.stdin.once("drain", res));
        }
      }
      if (closeStdin) {
        child.stdin.end();
      }
    })().catch(reject);
  });
}

test("manifest.json, package.json, catalog-index.json, and file layout conform to stdio-v1", () => {
  const manifest = JSON.parse(fs.readFileSync(path.join(PLUGIN_DIR, "manifest.json"), "utf8"));
  const pkg = JSON.parse(fs.readFileSync(path.join(PLUGIN_DIR, "package.json"), "utf8"));
  const catalog = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, "catalog-index.json"), "utf8"));

  assert.equal(manifest.manifest_schema, "yoao-extension-manifest/v1");
  assert.equal(manifest.extension_point, "format_adapter");
  assert.equal(manifest.plugin_id, "yoao.format.labelme-json");
  assert.equal(manifest.version, "3.0.0");
  assert.equal(manifest.protocol_version, PROTOCOL_VERSION);
  assert.deepEqual(manifest.entrypoint, ["node", "src/main.mjs"]);
  assert.deepEqual(manifest.capabilities, ["import", "export"]);
  assert.equal("resource" in manifest, false);
  assert.equal("allowed_egress_hosts" in manifest.extension, false);

  assert.equal(manifest.extension.format_id, FORMAT_ID);
  assert.equal(manifest.extension.adapter_version, ADAPTER_VERSION);
  assert.equal(manifest.extension.manifest_version, "1");
  assert.equal(manifest.extension.group, "labelme");
  assert.equal(manifest.extension.group_label, "LabelMe");
  assert.equal(manifest.extension.group_description, "LabelMe JSON desktop annotation format.");
  assert.deepEqual(manifest.extension.media_types, ["image"]);
  assert.deepEqual(manifest.extension.import.accept, [".json", ".ndjson"]);
  assert.equal(
    manifest.extension.import.options.properties.ignore_unsupported_shapes.default,
    true,
  );
  assert.equal(manifest.extension.export.options.properties.include_images.default, false);
  assert.equal(manifest.extension.export.includes_media, false);

  assert.equal(pkg.version, "3.0.0");
  assert.equal(pkg.scripts.start, "node src/main.mjs");
  assert.equal(pkg.scripts.test, "node --test test/plugin.test.mjs");

  assert.equal(fs.existsSync(path.join(PLUGIN_DIR, "Dockerfile")), false);
  assert.equal(fs.existsSync(path.join(PLUGIN_DIR, "src/server.mjs")), false);
  assert.equal(fs.existsSync(path.join(PLUGIN_DIR, "src/config.mjs")), false);

  const catalogEntry = catalog.plugins.find((entry) => entry.slug === "labelme-json");
  assert.ok(catalogEntry, "catalog-index.json must contain labelme-json");
  assert.equal(catalogEntry.version, "3.0.0");
  assert.equal(catalogEntry.protocol_version, "yoao-format-adapter/stdio-v1");
  assert.equal(catalogEntry.plugin_id, manifest.plugin_id);
});

test("parse_import handles single object, JSON array, NDJSON, label mapping, and open stdin", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "yoao-labelme-import-"));
  try {
    const doc1 = {
      version: "5.0.0",
      imagePath: "street/001.jpg",
      imageWidth: 200,
      imageHeight: 100,
      shapes: [
        {
          label: "vehicle",
          group_id: 7,
          shape_type: "rectangle",
          points: [
            [20, 10],
            [120, 60],
          ],
        },
        {
          label: "road",
          shape_type: "polygon",
          points: [
            [0, 50],
            [200, 50],
            [200, 100],
            [0, 100],
          ],
        },
      ],
    };
    const doc2 = {
      version: "5.0.0",
      imagePath: "street/002.jpg",
      imageWidth: 400,
      imageHeight: 200,
      shapes: [
        {
          label: "person",
          shape_type: "rectangle",
          points: [
            [40, 20],
            [200, 180],
          ],
        },
      ],
    };

    fs.writeFileSync(path.join(tmpDir, "single.json"), JSON.stringify(doc1, null, 2), "utf8");
    fs.writeFileSync(path.join(tmpDir, "array.json"), JSON.stringify([doc1, doc2], null, 2), "utf8");
    fs.writeFileSync(
      path.join(tmpDir, "batch.ndjson"),
      `${JSON.stringify(doc1)}\r\n\r\n${JSON.stringify(doc2)}\n`,
      "utf8",
    );

    const singleRes = await runPluginSubprocess(
      [
        {
          type: "meta",
          protocol_version: PROTOCOL_VERSION,
          operation: "parse_import",
          format_id: FORMAT_ID,
          media_type: "image",
          staged_sha256: "a".repeat(64),
          input_handle: "single.json",
          input_size_bytes: fs.statSync(path.join(tmpDir, "single.json")).size,
          mapping: { labels: { vehicle: "car" } },
          options: {},
        },
        { type: "end" },
      ],
      { env: { YOAO_FORMAT_INPUT_DIR: tmpDir }, closeStdin: false },
    );

    assert.equal(singleRes.code, 0, singleRes.stderr);
    assert.equal(singleRes.stderr, "");
    assert.equal(singleRes.frames.length, 2);
    assert.equal(singleRes.frames[0].type, "item");
    assert.equal(singleRes.frames[0].item.media_path, "street/001.jpg");
    assert.equal(singleRes.frames[0].item.width, 200);
    assert.equal(singleRes.frames[0].item.height, 100);
    assert.deepEqual(singleRes.frames[0].item.annotations[0], {
      class_name: "car",
      tool_unit_id: "bbox",
      geometry: { type: "bbox", x: 0.1, y: 0.1, w: 0.5, h: 0.5 },
      source_id: "0:7",
      attributes: {},
    });
    assert.equal(singleRes.frames[0].item.annotations[1].tool_unit_id, "region");
    assert.deepEqual(singleRes.frames[0].item.mask_objects, {});
    assert.deepEqual(singleRes.frames[0].item.losses, []);
    assert.deepEqual(singleRes.frames[0].item.warnings, []);
    assert.deepEqual(singleRes.frames[1], { type: "end", summary: { item_count: 1 } });

    const arrayRes = await runPluginSubprocess(
      [
        {
          type: "meta",
          protocol_version: PROTOCOL_VERSION,
          operation: "parse_import",
          format_id: FORMAT_ID,
          media_type: "image",
          input_handle: "array.json",
          mapping: { vehicle: "car" },
          options: {},
        },
        { type: "end" },
      ],
      { env: { YOAO_FORMAT_INPUT_DIR: tmpDir } },
    );

    assert.equal(arrayRes.code, 0, arrayRes.stderr);
    assert.equal(arrayRes.frames.length, 3);
    assert.equal(arrayRes.frames[0].item.media_path, "street/001.jpg");
    assert.equal(arrayRes.frames[0].item.annotations[0].class_name, "car");
    assert.equal(arrayRes.frames[1].item.media_path, "street/002.jpg");
    assert.deepEqual(arrayRes.frames[2], { type: "end", summary: { item_count: 2 } });

    const ndjsonRes = await runPluginSubprocess(
      [
        {
          type: "meta",
          protocol_version: PROTOCOL_VERSION,
          operation: "parse_import",
          format_id: FORMAT_ID,
          media_type: "image",
          input_handle: "batch.ndjson",
          mapping: {},
          options: {},
        },
        { type: "end" },
      ],
      { env: { YOAO_FORMAT_INPUT_DIR: tmpDir } },
    );

    assert.equal(ndjsonRes.code, 0, ndjsonRes.stderr);
    assert.equal(ndjsonRes.frames.length, 3);
    assert.equal(ndjsonRes.frames[0].item.media_path, "street/001.jpg");
    assert.equal(ndjsonRes.frames[1].item.media_path, "street/002.jpg");
    assert.deepEqual(ndjsonRes.frames[2], { type: "end", summary: { item_count: 2 } });
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("parse_import unsupported shape emits warning by default and fails when ignore_unsupported_shapes is false", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "yoao-labelme-shape-"));
  try {
    const doc = {
      version: "5.0.0",
      imagePath: "street/003.jpg",
      imageWidth: 100,
      imageHeight: 100,
      shapes: [
        { label: "dot", shape_type: "circle", points: [[50, 50], [60, 50]] },
        { label: "car", shape_type: "rectangle", points: [[10, 10], [50, 50]] },
      ],
    };
    fs.writeFileSync(path.join(tmpDir, "unsupported.json"), JSON.stringify(doc), "utf8");

    const warnRes = await runPluginSubprocess(
      [
        {
          type: "meta",
          protocol_version: PROTOCOL_VERSION,
          operation: "parse_import",
          format_id: FORMAT_ID,
          media_type: "image",
          input_handle: "unsupported.json",
          mapping: {},
          options: {},
        },
        { type: "end" },
      ],
      { env: { YOAO_FORMAT_INPUT_DIR: tmpDir } },
    );

    assert.equal(warnRes.code, 0, warnRes.stderr);
    assert.equal(warnRes.frames[0].type, "item");
    assert.equal(warnRes.frames[0].item.annotations.length, 1);
    assert.deepEqual(warnRes.frames[0].item.warnings, [
      { code: "unsupported_geometry", shape_type: "circle", index: 0 },
    ]);
    assert.deepEqual(warnRes.frames[1], { type: "end", summary: { item_count: 1 } });

    const errRes = await runPluginSubprocess(
      [
        {
          type: "meta",
          protocol_version: PROTOCOL_VERSION,
          operation: "parse_import",
          format_id: FORMAT_ID,
          media_type: "image",
          input_handle: "unsupported.json",
          mapping: {},
          options: { ignore_unsupported_shapes: false },
        },
        { type: "end" },
      ],
      { env: { YOAO_FORMAT_INPUT_DIR: tmpDir } },
    );

    assert.notEqual(errRes.code, 0);
    assert.equal(errRes.frames.length, 1);
    assert.equal(errRes.frames[0].type, "error");
    assert.equal(errRes.frames[0].code, "unsupported_shape");
    assert.match(errRes.stderr, /unsupported_shape/);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("parse_import rejects path traversal, absolute paths, and escaping symlinks on input_handle", async () => {
  const outerDir = fs.mkdtempSync(path.join(os.tmpdir(), "yoao-labelme-sec-"));
  const inputDir = path.join(outerDir, "input");
  fs.mkdirSync(inputDir);
  const secretFile = path.join(outerDir, "secret.json");
  fs.writeFileSync(
    secretFile,
    JSON.stringify({ imagePath: "x.jpg", imageWidth: 10, imageHeight: 10, shapes: [] }),
    "utf8",
  );
  const escapeLink = path.join(inputDir, "escape.json");
  fs.symlinkSync(secretFile, escapeLink);

  try {
    for (const badHandle of ["../secret.json", secretFile, "escape.json", "sub/../../secret.json"]) {
      const res = await runPluginSubprocess(
        [
          {
            type: "meta",
            protocol_version: PROTOCOL_VERSION,
            operation: "parse_import",
            format_id: FORMAT_ID,
            media_type: "image",
            input_handle: badHandle,
            mapping: {},
            options: {},
          },
          { type: "end" },
        ],
        { env: { YOAO_FORMAT_INPUT_DIR: inputDir } },
      );

      assert.notEqual(res.code, 0, `expected failure for input_handle=${badHandle}`);
      assert.equal(res.frames.length, 1);
      assert.equal(res.frames[0].type, "error");
      assert.equal(res.frames[0].code, "invalid_input_handle");
    }
  } finally {
    fs.rmSync(outerDir, { recursive: true, force: true });
  }
});

test("parse_import streams a >32 MiB JSON array of 60 images with bounded NDJSON lines", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "yoao-labelme-bigimport-"));
  const bigPath = path.join(tmpDir, "large_array.json");
  const itemCount = 60;
  const fakeImageData = "A".repeat(600 * 1024);

  try {
    const out = fs.createWriteStream(bigPath, { encoding: "utf8" });
    out.write("[\n");
    for (let i = 0; i < itemCount; i += 1) {
      const doc = {
        version: "5.0.0",
        flags: {},
        imagePath: `batch/img_${String(i).padStart(3, "0")}.jpg`,
        imageData: fakeImageData,
        imageWidth: 1000,
        imageHeight: 1000,
        shapes: [
          {
            label: "object",
            shape_type: "rectangle",
            points: [
              [10 + i, 20],
              [200 + i, 300],
            ],
          },
        ],
      };
      const sep = i === itemCount - 1 ? "\n" : ",\n";
      if (!out.write(`${JSON.stringify(doc)}${sep}`)) {
        await new Promise((res) => out.once("drain", res));
      }
    }
    out.end("]\n");
    await new Promise((res, rej) => {
      out.on("finish", res);
      out.on("error", rej);
    });

    const stat = fs.statSync(bigPath);
    assert.ok(stat.size > 32 * 1024 * 1024, `expected > 32 MiB input, got ${stat.size}`);

    const res = await runPluginSubprocess(
      [
        {
          type: "meta",
          protocol_version: PROTOCOL_VERSION,
          operation: "parse_import",
          format_id: FORMAT_ID,
          media_type: "image",
          input_handle: "large_array.json",
          input_size_bytes: stat.size,
          mapping: {},
          options: {},
        },
        { type: "end" },
      ],
      { env: { YOAO_FORMAT_INPUT_DIR: tmpDir } },
    );

    assert.equal(res.code, 0, res.stderr);
    assert.equal(res.stderr, "");
    assert.ok(res.maxLineBytes < MAX_LINE_BYTES, `stdout line exceeded 4 MiB: ${res.maxLineBytes}`);
    assert.equal(res.frames.length, itemCount + 1);
    assert.equal(res.frames[0].type, "item");
    assert.equal(res.frames[0].item.media_path, "batch/img_000.jpg");
    assert.equal(res.frames[itemCount - 1].item.media_path, "batch/img_059.jpg");
    assert.deepEqual(res.frames[itemCount], { type: "end", summary: { item_count: itemCount } });
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("render_export streams bbox, polygon, include_images media_ref, case-insensitive deduplication, and long filenames", async () => {
  const uid1 = "11111111-1111-4111-8111-111111111111";
  const uid2 = "22222222-2222-4222-8222-222222222222";
  const uid3 = "33333333-3333-4333-8333-333333333333";
  const uidLong1 = "44444444-4444-4444-8444-444444444444";
  const uidLong2 = "55555555-5555-4555-8555-555555555555";
  const longName = `${"a".repeat(300)}.png`;

  const res = await runPluginSubprocess([
    {
      type: "meta",
      protocol_version: PROTOCOL_VERSION,
      operation: "render_export",
      format_id: FORMAT_ID,
      media_type: "image",
      options: { include_images: true },
    },
    {
      type: "task",
      task: {
        task_id: uid1,
        display_id: 1,
        file_path: "dir1/Photo.jpg",
        width: 200,
        height: 100,
        annotations: [
          { class_name: "car", geometry: { type: "bbox", x: 0.1, y: 0.1, w: 0.5, h: 0.5 } },
          {
            class_name: "road",
            geometry: {
              type: "polygon",
              points: [
                [0, 0.5],
                [1, 0.5],
                [1, 1],
                [0, 1],
              ],
            },
          },
        ],
        mask_objects: {},
      },
    },
    {
      type: "task",
      task: {
        task_id: uid2,
        display_id: 2,
        file_path: "dir2/photo.PNG",
        width: 200,
        height: 100,
        annotations: [],
        mask_objects: {},
      },
    },
    {
      type: "task",
      task: {
        task_id: uid3,
        display_id: 3,
        file_path: "dir.with.dots/frame_noext",
        width: 200,
        height: 100,
        annotations: [],
        mask_objects: {},
      },
    },
    {
      type: "task",
      task: {
        file_path: "no-task-id/sample.webp",
        width: 200,
        height: 100,
        annotations: [],
        mask_objects: {},
      },
    },
    {
      type: "task",
      task: {
        task_id: uidLong1,
        file_path: `legacy/dir1/${longName}`,
        width: 200,
        height: 100,
        annotations: [],
        mask_objects: {},
      },
    },
    {
      type: "task",
      task: {
        task_id: uidLong2,
        file_path: `legacy/dir2/${longName}`,
        width: 200,
        height: 100,
        annotations: [],
        mask_objects: {},
      },
    },
    { type: "end" },
  ]);

  assert.equal(res.code, 0, res.stderr);
  assert.equal(res.stderr, "");

  const mediaRefs = res.frames.filter((f) => f.type === "media_ref");
  const files = res.frames.filter((f) => f.type === "file");
  const endFrame = res.frames[res.frames.length - 1];

  assert.deepEqual(mediaRefs, [
    { type: "media_ref", task_id: uid1, export_path: "images/Photo.jpg" },
    { type: "media_ref", task_id: uid2, export_path: "images/photo_1.png" },
    { type: "media_ref", task_id: uid3, export_path: "images/frame_noext.jpg" },
    { type: "media_ref", task_id: uidLong1, export_path: `images/${"a".repeat(120)}.png` },
    { type: "media_ref", task_id: uidLong2, export_path: `images/${"a".repeat(120)}_1.png` },
  ]);

  assert.deepEqual(
    files.map((f) => f.path),
    [
      "Photo.json",
      "photo_1.json",
      "frame_noext.json",
      "sample.json",
      `${"a".repeat(120)}.json`,
      `${"a".repeat(120)}_1.json`,
    ],
  );
  for (const f of files) {
    assert.equal(f.encoding, "utf-8");
    assert.ok(f.path.length <= 255);
  }

  const firstDoc = JSON.parse(files[0].content);
  assert.equal(firstDoc.version, "5.0.0");
  assert.equal(firstDoc.imageData, null);
  assert.equal(firstDoc.imagePath, "images/Photo.jpg");
  assert.equal(firstDoc.imageWidth, 200);
  assert.equal(firstDoc.imageHeight, 100);
  assert.equal(firstDoc.shapes.length, 2);
  assert.deepEqual(firstDoc.shapes[0], {
    label: "car",
    points: [
      [20, 10],
      [120, 60],
    ],
    group_id: null,
    shape_type: "rectangle",
    flags: {},
  });
  assert.equal(firstDoc.shapes[1].shape_type, "polygon");

  const noTaskDoc = JSON.parse(files[3].content);
  assert.equal(noTaskDoc.imagePath, "no-task-id/sample.webp");

  assert.deepEqual(endFrame, {
    type: "end",
    summary: { file_count: 6, media_ref_count: 5 },
  });
});

test("render_export streams >32 MiB via 256 KiB file_chunk frames with every NDJSON line < 4 MiB", async () => {
  const taskCount = 55;
  const densePoints = Array.from({ length: 16000 }, (_, i) => [
    ((i % 1000) + 0.123456) / 1000,
    (Math.floor(i / 1000) + 0.654321) / 1000,
  ]);

  const child = spawn(process.execPath, [MAIN_PATH], {
    cwd: PLUGIN_DIR,
    env: { ...process.env, YOAO_FORMAT_PACKAGE_DIR: PLUGIN_DIR },
    stdio: ["pipe", "pipe", "pipe"],
  });

  let stderr = "";
  child.stderr.setEncoding("utf8");
  child.stderr.on("data", (chunk) => {
    stderr += chunk;
  });

  let maxLineBytes = 0;
  let totalExportBytes = 0;
  let fileChunkFrames = 0;
  let completedFiles = 0;
  let endFrame = null;

  let currentPath = null;
  let expectedSeq = 0;
  let currentBuffers = [];
  let firstReassembledDoc = null;

  const rl = readline.createInterface({
    input: child.stdout,
    crlfDelay: Infinity,
  });

  const readDone = new Promise((resolve, reject) => {
    rl.on("line", (line) => {
      if (!line.trim()) {
        return;
      }
      const lineBytes = Buffer.byteLength(line, "utf8");
      if (lineBytes > maxLineBytes) {
        maxLineBytes = lineBytes;
      }
      const frame = JSON.parse(line);
      if (frame.type === "file_chunk") {
        fileChunkFrames += 1;
        assert.equal(frame.encoding, "base64");
        if (currentPath === null) {
          currentPath = frame.path;
          expectedSeq = 0;
        }
        assert.equal(frame.path, currentPath);
        assert.equal(frame.seq, expectedSeq);
        expectedSeq += 1;

        const raw = Buffer.from(frame.data, "base64");
        assert.ok(raw.length > 0 && raw.length <= FILE_CHUNK_BYTES);
        totalExportBytes += raw.length;
        if (completedFiles === 0) {
          currentBuffers.push(raw);
        }
        if (frame.eof) {
          if (completedFiles === 0) {
            firstReassembledDoc = JSON.parse(Buffer.concat(currentBuffers).toString("utf8"));
            currentBuffers = [];
          }
          completedFiles += 1;
          currentPath = null;
        }
      } else if (frame.type === "end") {
        endFrame = frame;
      } else {
        reject(new Error(`Unexpected frame type in large export: ${frame.type}`));
      }
    });
    rl.on("error", reject);
    child.on("error", reject);
    child.on("close", (code) => {
      rl.close();
      resolve(code);
    });
  });

  const writeLine = async (obj) => {
    const line = `${JSON.stringify(obj)}\n`;
    if (!child.stdin.write(line)) {
      await new Promise((res) => child.stdin.once("drain", res));
    }
  };

  await writeLine({
    type: "meta",
    protocol_version: PROTOCOL_VERSION,
    operation: "render_export",
    format_id: FORMAT_ID,
    media_type: "image",
    options: { include_images: false },
  });

  for (let i = 0; i < taskCount; i += 1) {
    await writeLine({
      type: "task",
      task: {
        task_id: `00000000-0000-4000-8000-${String(i).padStart(12, "0")}`,
        display_id: i + 1,
        file_path: `dense/frame_${String(i).padStart(3, "0")}.jpg`,
        width: 1000,
        height: 1000,
        annotations: [
          {
            class_name: "contour",
            geometry: { type: "polygon", points: densePoints },
          },
        ],
        mask_objects: {},
      },
    });
  }
  await writeLine({ type: "end" });
  child.stdin.end();

  const exitCode = await readDone;
  assert.equal(exitCode, 0, stderr);
  assert.equal(stderr, "");
  assert.ok(
    totalExportBytes > 32 * 1024 * 1024,
    `expected > 32 MiB exported bytes, got ${totalExportBytes}`,
  );
  assert.ok(maxLineBytes < MAX_LINE_BYTES, `stdout line exceeded 4 MiB: ${maxLineBytes}`);
  assert.ok(fileChunkFrames >= taskCount * 2, "expected multiple file_chunk frames per large file");
  assert.equal(completedFiles, taskCount);
  assert.equal(firstReassembledDoc.version, "5.0.0");
  assert.equal(firstReassembledDoc.imagePath, "dense/frame_000.jpg");
  assert.equal(firstReassembledDoc.shapes[0].points.length, densePoints.length);
  assert.deepEqual(endFrame, {
    type: "end",
    summary: { file_count: taskCount, media_ref_count: 0 },
  });
});

test("streamLabelMeDocuments handles BOM, escaped braces/quotes, and tiny byte chunks across UTF-8", async () => {
  const payload = Buffer.from(
    `\uFEFF${JSON.stringify([
      {
        imagePath: 'dir/车辆 "a}b\\c".jpg',
        imageWidth: 100,
        imageHeight: 100,
        shapes: [{ label: '标签\\"}{[]', shape_type: "rectangle", points: [[0, 0], [10, 10]] }],
      },
      {
        imagePath: "dir/second.jpg",
        imageWidth: 50,
        imageHeight: 50,
        shapes: [],
      },
    ])}`,
    "utf8",
  );
  const chunks = [];
  for (let i = 0; i < payload.length; i += 7) {
    chunks.push(payload.subarray(i, i + 7));
  }
  const docs = [];
  for await (const doc of streamLabelMeDocuments(Readable.from(chunks))) {
    docs.push(doc);
  }
  assert.equal(docs.length, 2);
  assert.equal(docs[0].imagePath, 'dir/车辆 "a}b\\c".jpg');
  assert.equal(docs[0].shapes[0].label, '标签\\"}{[]');
  assert.equal(docs[1].imagePath, "dir/second.jpg");
});

test("invalid protocol_version is rejected with an error frame and non-zero exit", async () => {
  const res = await runPluginSubprocess([
    {
      type: "meta",
      protocol_version: "yoao-format-adapter/v2",
      operation: "render_export",
      format_id: FORMAT_ID,
      media_type: "image",
      options: {},
    },
    { type: "end" },
  ]);

  assert.notEqual(res.code, 0);
  assert.equal(res.frames.length, 1);
  assert.equal(res.frames[0].type, "error");
  assert.equal(res.frames[0].code, "invalid_protocol");
  assert.match(res.stderr, /invalid_protocol/);
});
