import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";
import { fileURLToPath } from "node:url";

import {
  AdapterError,
  FORMAT_ID,
  PROTOCOL_VERSION,
  createLabelMeExporter,
  parseLabelMeDocument,
  streamLabelMeDocuments,
} from "./converter.mjs";

export function resolveInputHandle(inputDir, inputHandle) {
  if (typeof inputDir !== "string" || !inputDir.trim()) {
    throw new AdapterError("invalid_input_handle", "YOAO_FORMAT_INPUT_DIR is required");
  }
  if (typeof inputHandle !== "string" || !inputHandle.trim()) {
    throw new AdapterError("invalid_input_handle", "input_handle is required");
  }
  if (inputHandle.includes("\0")) {
    throw new AdapterError("invalid_input_handle", "input_handle contains NUL byte");
  }
  if (
    path.isAbsolute(inputHandle) ||
    inputHandle.startsWith("/") ||
    inputHandle.startsWith("\\") ||
    /^[A-Za-z]:/.test(inputHandle)
  ) {
    throw new AdapterError("invalid_input_handle", "input_handle must be a relative path");
  }
  const segments = inputHandle.split(/[/\\]/);
  if (segments.some((seg) => seg === "..")) {
    throw new AdapterError("invalid_input_handle", "input_handle must not contain '..'");
  }

  let realRoot;
  try {
    realRoot = fs.realpathSync(inputDir);
  } catch {
    throw new AdapterError("invalid_input_handle", "YOAO_FORMAT_INPUT_DIR does not exist");
  }
  if (!fs.statSync(realRoot).isDirectory()) {
    throw new AdapterError("invalid_input_handle", "YOAO_FORMAT_INPUT_DIR is not a directory");
  }

  const candidate = path.resolve(realRoot, inputHandle);
  const lexicalRel = path.relative(realRoot, candidate);
  if (!lexicalRel || lexicalRel === "." || lexicalRel.startsWith("..") || path.isAbsolute(lexicalRel)) {
    throw new AdapterError("invalid_input_handle", "input_handle escapes YOAO_FORMAT_INPUT_DIR");
  }

  let realTarget;
  try {
    realTarget = fs.realpathSync(candidate);
  } catch {
    throw new AdapterError("invalid_input_handle", `input_handle not found: ${inputHandle}`);
  }
  const realRel = path.relative(realRoot, realTarget);
  if (!realRel || realRel === "." || realRel.startsWith("..") || path.isAbsolute(realRel)) {
    throw new AdapterError("invalid_input_handle", "input_handle symlink escapes YOAO_FORMAT_INPUT_DIR");
  }
  if (!fs.statSync(realTarget).isFile()) {
    throw new AdapterError("invalid_input_handle", "input_handle must refer to a regular file");
  }

  return realTarget;
}

async function writeFrame(stream, frame) {
  const line = `${JSON.stringify(frame)}\n`;
  if (!stream.write(line)) {
    await new Promise((resolve, reject) => {
      const cleanup = () => {
        stream.off("drain", onDrain);
        stream.off("error", onError);
      };
      const onDrain = () => {
        cleanup();
        resolve();
      };
      const onError = (err) => {
        cleanup();
        reject(err);
      };
      stream.once("drain", onDrain);
      stream.once("error", onError);
    });
  }
}

async function nextFrame(iter) {
  while (true) {
    const { value, done } = await iter.next();
    if (done) {
      return null;
    }
    const trimmed = value.trim();
    if (!trimmed) {
      continue;
    }
    let parsed;
    try {
      parsed = JSON.parse(trimmed);
    } catch {
      throw new AdapterError("invalid_frame", "Stdin line is not valid JSON");
    }
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new AdapterError("invalid_frame", "Stdin frame must be a JSON object");
    }
    return parsed;
  }
}

function validateMeta(meta) {
  if (!meta || meta.type !== "meta") {
    throw new AdapterError("invalid_frame", "First stdin frame must be a meta frame");
  }
  if (meta.protocol_version !== PROTOCOL_VERSION) {
    throw new AdapterError(
      "invalid_protocol",
      `Unsupported protocol_version: ${String(meta.protocol_version ?? "")}`,
    );
  }
  if (meta.format_id !== FORMAT_ID) {
    throw new AdapterError(
      "invalid_format",
      `Unsupported format_id: ${String(meta.format_id ?? "")}`,
    );
  }
  if (meta.media_type !== undefined && meta.media_type !== "image") {
    throw new AdapterError(
      "unsupported_media_type",
      `Unsupported media_type: ${String(meta.media_type)}`,
    );
  }
  if (meta.operation !== "parse_import" && meta.operation !== "render_export") {
    throw new AdapterError(
      "invalid_operation",
      `Unsupported operation: ${String(meta.operation ?? "")}`,
    );
  }
}

export async function runStdioSession({
  stdin = process.stdin,
  stdout = process.stdout,
  stderr = process.stderr,
  env = process.env,
} = {}) {
  const rl = readline.createInterface({
    input: stdin,
    crlfDelay: Infinity,
  });
  const iter = rl[Symbol.asyncIterator]();

  try {
    const meta = await nextFrame(iter);
    validateMeta(meta);

    if (meta.operation === "parse_import") {
      const resolvedPath = resolveInputHandle(env.YOAO_FORMAT_INPUT_DIR, meta.input_handle);
      const endFrame = await nextFrame(iter);
      if (!endFrame || endFrame.type !== "end") {
        throw new AdapterError("invalid_frame", "Expected end frame after parse_import meta");
      }

      const mapping = meta.mapping && typeof meta.mapping === "object" ? meta.mapping : {};
      const options = meta.options && typeof meta.options === "object" ? meta.options : {};
      let itemCount = 0;

      const fileStream = fs.createReadStream(resolvedPath, {
        encoding: "utf8",
        highWaterMark: 64 * 1024,
      });
      for await (const doc of streamLabelMeDocuments(fileStream)) {
        const item = parseLabelMeDocument(doc, mapping, options);
        await writeFrame(stdout, { type: "item", item });
        itemCount += 1;
      }

      await writeFrame(stdout, {
        type: "end",
        summary: { item_count: itemCount },
      });
      return 0;
    }

    const options = meta.options && typeof meta.options === "object" ? meta.options : {};
    const exporter = createLabelMeExporter(options);
    const emit = (frame) => writeFrame(stdout, frame);

    while (true) {
      const frame = await nextFrame(iter);
      if (!frame) {
        throw new AdapterError("invalid_frame", "Unexpected EOF before end frame");
      }
      if (frame.type === "end") {
        break;
      }
      if (frame.type !== "task") {
        throw new AdapterError(
          "invalid_frame",
          `Unexpected frame type in render_export: ${String(frame.type ?? "")}`,
        );
      }
      await exporter.writeTask(frame.task, emit);
    }

    await writeFrame(stdout, {
      type: "end",
      summary: exporter.summary(),
    });
    return 0;
  } catch (err) {
    const code = err instanceof AdapterError ? err.code : "internal_error";
    const message = err instanceof Error ? err.message : String(err);
    stderr.write(`[yoao.format.labelme-json] ${code}: ${message}\n`);
    try {
      await writeFrame(stdout, { type: "error", code, message });
    } catch (writeErr) {
      stderr.write(
        `[yoao.format.labelme-json] failed to write error frame: ${
          writeErr instanceof Error ? writeErr.message : String(writeErr)
        }\n`,
      );
    }
    return 1;
  } finally {
    rl.close();
  }
}

const isEntrypoint =
  process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (isEntrypoint) {
  runStdioSession()
    .then((exitCode) => {
      process.exitCode = exitCode;
      if (typeof process.stdin.unref === "function") {
        process.stdin.unref();
      }
    })
    .catch((err) => {
      process.stderr.write(
        `[yoao.format.labelme-json] fatal: ${err instanceof Error ? err.message : String(err)}\n`,
      );
      process.exitCode = 1;
      if (typeof process.stdin.unref === "function") {
        process.stdin.unref();
      }
    });
}
