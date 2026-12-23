import { StringDecoder } from "node:string_decoder";

export const PROTOCOL_VERSION = "yoao-format-adapter/stdio-v1";
export const FORMAT_ID = "labelme-json";
export const ADAPTER_VERSION = "3.0.0";
export const MANIFEST_VERSION = "1";
export const FILE_CHUNK_BYTES = 256 * 1024;

export class AdapterError extends Error {
  constructor(code, message) {
    super(message);
    this.name = "AdapterError";
    this.code = code;
  }
}

function mapLabel(raw, mapping) {
  const labels =
    mapping && typeof mapping === "object" && mapping.labels && typeof mapping.labels === "object"
      ? mapping.labels
      : mapping && typeof mapping === "object"
        ? mapping
        : {};
  const mapped = Object.prototype.hasOwnProperty.call(labels, raw) ? labels[raw] : raw;
  return String(mapped).trim();
}

function requireFiniteNumber(value, label) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new AdapterError("invalid_payload", `${label} must be a finite number`);
  }
  return value;
}

function clamp01(value, label) {
  return Math.max(0, Math.min(1, requireFiniteNumber(value, label)));
}

export function parseLabelMeDocument(doc, mapping = {}, options = {}) {
  if (!doc || typeof doc !== "object" || Array.isArray(doc)) {
    throw new AdapterError("invalid_payload", "LabelMe JSON item must be an object");
  }
  const mediaPath = String(doc.imagePath || "").trim();
  if (!mediaPath) {
    throw new AdapterError("invalid_payload", "LabelMe JSON requires imagePath");
  }
  const width = doc.imageWidth;
  const height = doc.imageHeight;
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    throw new AdapterError(
      "invalid_payload",
      "LabelMe JSON imageWidth and imageHeight must be positive integers",
    );
  }
  const ignoreUnsupported = options?.ignore_unsupported_shapes !== false;
  const shapes = Array.isArray(doc.shapes) ? doc.shapes : [];
  const annotations = [];
  const warnings = [];

  for (let idx = 0; idx < shapes.length; idx += 1) {
    const shape = shapes[idx];
    if (!shape || typeof shape !== "object") {
      continue;
    }
    const rawLabel = String(shape.label || "").trim();
    if (!rawLabel) {
      throw new AdapterError("invalid_payload", `LabelMe shape at index ${idx} requires label`);
    }
    const className = mapLabel(rawLabel, mapping);
    const shapeType = String(shape.shape_type || "polygon").toLowerCase();
    const points = Array.isArray(shape.points) ? shape.points : [];
    const sourceId =
      shape.group_id !== undefined && shape.group_id !== null
        ? `${idx}:${shape.group_id}`
        : String(idx);

    if (shapeType === "rectangle") {
      if (points.length !== 2) {
        throw new AdapterError(
          "invalid_payload",
          `LabelMe rectangle at index ${idx} requires exactly 2 points`,
        );
      }
      const [p1, p2] = points;
      if (!Array.isArray(p1) || !Array.isArray(p2) || p1.length < 2 || p2.length < 2) {
        throw new AdapterError(
          "invalid_payload",
          `LabelMe rectangle at index ${idx} has invalid coordinates`,
        );
      }
      const x1 = clamp01(
        requireFiniteNumber(p1[0], `rectangle[${idx}].p1.x`) / width,
        `rectangle[${idx}].x1`,
      );
      const y1 = clamp01(
        requireFiniteNumber(p1[1], `rectangle[${idx}].p1.y`) / height,
        `rectangle[${idx}].y1`,
      );
      const x2 = clamp01(
        requireFiniteNumber(p2[0], `rectangle[${idx}].p2.x`) / width,
        `rectangle[${idx}].x2`,
      );
      const y2 = clamp01(
        requireFiniteNumber(p2[1], `rectangle[${idx}].p2.y`) / height,
        `rectangle[${idx}].y2`,
      );
      const x = Math.min(x1, x2);
      const y = Math.min(y1, y2);
      const w = Math.abs(x2 - x1);
      const h = Math.abs(y2 - y1);
      if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
        throw new AdapterError("invalid_payload", `LabelMe rectangle at index ${idx} has zero area`);
      }
      annotations.push({
        class_name: className,
        tool_unit_id: "bbox",
        geometry: { type: "bbox", x, y, w, h },
        source_id: sourceId,
        attributes: {},
      });
    } else if (shapeType === "polygon") {
      if (points.length < 3) {
        throw new AdapterError(
          "invalid_payload",
          `LabelMe polygon at index ${idx} requires at least 3 points`,
        );
      }
      const normalized = points.map((pt, ptIdx) => {
        if (!Array.isArray(pt) || pt.length < 2) {
          throw new AdapterError(
            "invalid_payload",
            `LabelMe polygon at index ${idx} has invalid point`,
          );
        }
        return [
          clamp01(
            requireFiniteNumber(pt[0], `polygon[${idx}].p[${ptIdx}].x`) / width,
            `polygon[${idx}].x`,
          ),
          clamp01(
            requireFiniteNumber(pt[1], `polygon[${idx}].p[${ptIdx}].y`) / height,
            `polygon[${idx}].y`,
          ),
        ];
      });
      annotations.push({
        class_name: className,
        tool_unit_id: "region",
        geometry: { type: "polygon", points: normalized },
        source_id: sourceId,
        attributes: {},
      });
    } else if (ignoreUnsupported) {
      warnings.push({ code: "unsupported_geometry", shape_type: shapeType, index: idx });
    } else {
      throw new AdapterError("unsupported_shape", `Unsupported LabelMe shape_type: ${shapeType}`);
    }
  }

  return {
    media_path: mediaPath,
    width,
    height,
    annotations,
    mask_objects: {},
    losses: [],
    warnings,
  };
}

const CH_TAB = 9;
const CH_LF = 10;
const CH_CR = 13;
const CH_SPACE = 32;
const CH_QUOTE = 34;
const CH_COMMA = 44;
const CH_MINUS = 45;
const CH_ZERO = 48;
const CH_NINE = 57;
const CH_LBRACKET = 91;
const CH_BACKSLASH = 92;
const CH_RBRACKET = 93;
const CH_F = 102;
const CH_N = 110;
const CH_T = 116;
const CH_LBRACE = 123;
const CH_RBRACE = 125;

const STATE_START = 0;
const STATE_ARRAY_START_OR_END = 1;
const STATE_ARRAY_EXPECT_OBJECT = 2;
const STATE_IN_OBJECT = 3;
const STATE_AFTER_ARRAY_OBJECT = 4;
const STATE_AFTER_NDJSON_OBJECT = 5;
const STATE_AFTER_ROOT_END = 6;

function isWhitespace(code) {
  return code === CH_SPACE || code === CH_TAB || code === CH_LF || code === CH_CR;
}

function isNonObjectJsonStart(code) {
  return (
    code === CH_QUOTE ||
    code === CH_LBRACKET ||
    code === CH_MINUS ||
    (code >= CH_ZERO && code <= CH_NINE) ||
    code === CH_T ||
    code === CH_F ||
    code === CH_N
  );
}

function parseObjectSlice(raw) {
  try {
    return JSON.parse(raw);
  } catch {
    throw new AdapterError("invalid_payload", "LabelMe payload is not valid JSON");
  }
}

export async function* streamLabelMeDocuments(readable) {
  const decoder = new StringDecoder("utf8");
  let state = STATE_START;
  let isArrayMode = false;
  let isFirstChunk = true;
  let sawNewline = false;
  let depth = 0;
  let inString = false;
  let escaped = false;
  let objParts = [];

  for await (const rawChunk of readable) {
    let chunk = typeof rawChunk === "string" ? rawChunk : decoder.write(rawChunk);
    if (!chunk) {
      continue;
    }
    if (isFirstChunk) {
      isFirstChunk = false;
      if (chunk.charCodeAt(0) === 0xfeff) {
        chunk = chunk.slice(1);
        if (!chunk) {
          continue;
        }
      }
    }

    let sliceStart = state === STATE_IN_OBJECT ? 0 : -1;
    const len = chunk.length;

    for (let i = 0; i < len; i += 1) {
      const code = chunk.charCodeAt(i);

      if (state === STATE_IN_OBJECT) {
        if (inString) {
          if (escaped) {
            escaped = false;
          } else if (code === CH_BACKSLASH) {
            escaped = true;
          } else if (code === CH_QUOTE) {
            inString = false;
          }
          continue;
        }
        if (code === CH_QUOTE) {
          inString = true;
        } else if (code === CH_LBRACE || code === CH_LBRACKET) {
          depth += 1;
        } else if (code === CH_RBRACE || code === CH_RBRACKET) {
          depth -= 1;
          if (depth === 0) {
            if (code !== CH_RBRACE) {
              throw new AdapterError("invalid_payload", "LabelMe payload is not valid JSON");
            }
            objParts.push(chunk.slice(sliceStart, i + 1));
            const raw = objParts.length === 1 ? objParts[0] : objParts.join("");
            objParts = [];
            sliceStart = -1;
            yield parseObjectSlice(raw);
            if (isArrayMode) {
              state = STATE_AFTER_ARRAY_OBJECT;
            } else {
              state = STATE_AFTER_NDJSON_OBJECT;
              sawNewline = false;
            }
          }
        }
        continue;
      }

      if (state === STATE_START) {
        if (isWhitespace(code)) {
          continue;
        }
        if (code === CH_LBRACKET) {
          isArrayMode = true;
          state = STATE_ARRAY_START_OR_END;
        } else if (code === CH_LBRACE) {
          isArrayMode = false;
          state = STATE_IN_OBJECT;
          sliceStart = i;
          depth = 1;
          inString = false;
          escaped = false;
        } else {
          throw new AdapterError(
            "invalid_payload",
            "LabelMe payload must be a LabelMe JSON object, array, or NDJSON",
          );
        }
        continue;
      }

      if (state === STATE_ARRAY_START_OR_END) {
        if (isWhitespace(code)) {
          continue;
        }
        if (code === CH_RBRACKET) {
          state = STATE_AFTER_ROOT_END;
        } else if (code === CH_LBRACE) {
          state = STATE_IN_OBJECT;
          sliceStart = i;
          depth = 1;
          inString = false;
          escaped = false;
        } else if (isNonObjectJsonStart(code)) {
          throw new AdapterError("invalid_payload", "LabelMe JSON item must be an object");
        } else {
          throw new AdapterError("invalid_payload", "LabelMe payload is not valid JSON");
        }
        continue;
      }

      if (state === STATE_ARRAY_EXPECT_OBJECT) {
        if (isWhitespace(code)) {
          continue;
        }
        if (code === CH_LBRACE) {
          state = STATE_IN_OBJECT;
          sliceStart = i;
          depth = 1;
          inString = false;
          escaped = false;
        } else if (isNonObjectJsonStart(code)) {
          throw new AdapterError("invalid_payload", "LabelMe JSON item must be an object");
        } else {
          throw new AdapterError("invalid_payload", "LabelMe payload is not valid JSON");
        }
        continue;
      }

      if (state === STATE_AFTER_ARRAY_OBJECT) {
        if (isWhitespace(code)) {
          continue;
        }
        if (code === CH_COMMA) {
          state = STATE_ARRAY_EXPECT_OBJECT;
        } else if (code === CH_RBRACKET) {
          state = STATE_AFTER_ROOT_END;
        } else {
          throw new AdapterError("invalid_payload", "LabelMe payload is not valid JSON");
        }
        continue;
      }

      if (state === STATE_AFTER_NDJSON_OBJECT) {
        if (code === CH_LF) {
          sawNewline = true;
          continue;
        }
        if (isWhitespace(code)) {
          continue;
        }
        if (code === CH_LBRACE) {
          if (!sawNewline) {
            throw new AdapterError(
              "invalid_payload",
              "Expected newline between NDJSON LabelMe objects",
            );
          }
          state = STATE_IN_OBJECT;
          sliceStart = i;
          depth = 1;
          inString = false;
          escaped = false;
        } else {
          throw new AdapterError(
            "invalid_payload",
            "Unexpected trailing content in LabelMe JSON payload",
          );
        }
        continue;
      }

      if (state === STATE_AFTER_ROOT_END) {
        if (!isWhitespace(code)) {
          throw new AdapterError(
            "invalid_payload",
            "Unexpected trailing content after LabelMe JSON array",
          );
        }
      }
    }

    if (state === STATE_IN_OBJECT && sliceStart >= 0) {
      objParts.push(sliceStart === 0 ? chunk : chunk.slice(sliceStart));
    }
  }

  const tail = decoder.end();
  if (tail) {
    throw new AdapterError("invalid_payload", "Invalid UTF-8 sequence at end of LabelMe payload");
  }

  if (state === STATE_START) {
    throw new AdapterError("invalid_payload", "LabelMe payload is empty");
  }
  if (state === STATE_IN_OBJECT) {
    throw new AdapterError("invalid_payload", "Unexpected end of LabelMe JSON object");
  }
  if (
    state === STATE_ARRAY_START_OR_END ||
    state === STATE_ARRAY_EXPECT_OBJECT ||
    state === STATE_AFTER_ARRAY_OBJECT
  ) {
    throw new AdapterError("invalid_payload", "Unexpected end of LabelMe JSON array");
  }
}

const MAX_STEM_LENGTH = 120;

function safeStem(filePath, index) {
  const leaf =
    String(filePath || `task_${index}`)
      .replaceAll("\\", "/")
      .split("/")
      .filter(Boolean)
      .pop() || `task_${index}`;
  const stem =
    leaf
      .replace(/\.[^.]+$/, "")
      .replace(/[^A-Za-z0-9._-]+/g, "_")
      .slice(0, MAX_STEM_LENGTH)
      .replace(/^\.+|\.+$/g, "") || `task_${index}`;
  return stem === "." || stem === ".." ? `task_${index}` : stem;
}

function safeImageExtension(filePath) {
  const leaf =
    String(filePath || "")
      .replaceAll("\\", "/")
      .split("/")
      .filter(Boolean)
      .pop() || "";
  const dotIdx = leaf.lastIndexOf(".");
  if (dotIdx > 0) {
    const ext = leaf.slice(dotIdx + 1).toLowerCase();
    if (/^[a-z0-9]{1,10}$/.test(ext)) {
      return ext;
    }
  }
  return "jpg";
}

export function createLabelMeExporter(options = {}) {
  const includeImages = Boolean(options && options.include_images === true);
  const usedPaths = new Set();
  let taskIndex = 0;
  let fileCount = 0;
  let mediaRefCount = 0;

  return {
    async writeTask(task, emit) {
      if (!task || typeof task !== "object" || Array.isArray(task)) {
        throw new AdapterError("invalid_frame", "task frame requires a task object");
      }
      const idx = taskIndex;
      taskIndex += 1;

      const width =
        typeof task.width === "number" && Number.isFinite(task.width) && task.width > 0
          ? task.width
          : 1000;
      const height =
        typeof task.height === "number" && Number.isFinite(task.height) && task.height > 0
          ? task.height
          : 1000;
      const shapes = [];

      for (const ann of Array.isArray(task.annotations) ? task.annotations : []) {
        const geom = ann && typeof ann.geometry === "object" ? ann.geometry : {};
        if (geom.type === "bbox") {
          const gx = requireFiniteNumber(geom.x, "bbox.x");
          const gy = requireFiniteNumber(geom.y, "bbox.y");
          const gw = requireFiniteNumber(geom.w, "bbox.w");
          const gh = requireFiniteNumber(geom.h, "bbox.h");
          shapes.push({
            label: String(ann.class_name || ""),
            points: [
              [gx * width, gy * height],
              [(gx + gw) * width, (gy + gh) * height],
            ],
            group_id: null,
            shape_type: "rectangle",
            flags: {},
          });
        } else if (geom.type === "polygon" && Array.isArray(geom.points)) {
          shapes.push({
            label: String(ann.class_name || ""),
            points: geom.points.map(([px, py]) => [
              requireFiniteNumber(px, "polygon.x") * width,
              requireFiniteNumber(py, "polygon.y") * height,
            ]),
            group_id: null,
            shape_type: "polygon",
            flags: {},
          });
        }
      }

      const base = safeStem(task.file_path, idx);
      let chosenStem = base;
      let relPath = `${chosenStem}.json`;
      let suffix = 1;
      while (usedPaths.has(relPath.toLowerCase())) {
        chosenStem = `${base}_${suffix}`;
        relPath = `${chosenStem}.json`;
        suffix += 1;
      }
      usedPaths.add(relPath.toLowerCase());

      const taskId = typeof task.task_id === "string" ? task.task_id.trim() : "";
      let imagePath = String(task.file_path || `${chosenStem}.jpg`);
      if (includeImages && taskId) {
        const ext = safeImageExtension(task.file_path);
        let mediaRelPath = `images/${chosenStem}.${ext}`;
        let mediaSuffix = 1;
        while (usedPaths.has(mediaRelPath.toLowerCase())) {
          mediaRelPath = `images/${chosenStem}_${mediaSuffix}.${ext}`;
          mediaSuffix += 1;
        }
        usedPaths.add(mediaRelPath.toLowerCase());
        await emit({
          type: "media_ref",
          task_id: taskId,
          export_path: mediaRelPath,
        });
        mediaRefCount += 1;
        imagePath = mediaRelPath;
      }

      const labelmeDoc = {
        version: "5.0.0",
        flags: {},
        shapes,
        imagePath,
        imageData: null,
        imageHeight: height,
        imageWidth: width,
      };
      const jsonStr = JSON.stringify(labelmeDoc, null, 2);
      const jsonBuf = Buffer.from(jsonStr, "utf8");

      if (jsonBuf.length <= FILE_CHUNK_BYTES) {
        await emit({
          type: "file",
          path: relPath,
          encoding: "utf-8",
          content: jsonStr,
        });
      } else {
        let seq = 0;
        for (let offset = 0; offset < jsonBuf.length; offset += FILE_CHUNK_BYTES) {
          const end = Math.min(offset + FILE_CHUNK_BYTES, jsonBuf.length);
          const chunkB64 = jsonBuf.subarray(offset, end).toString("base64");
          await emit({
            type: "file_chunk",
            path: relPath,
            seq,
            encoding: "base64",
            data: chunkB64,
            eof: end >= jsonBuf.length,
          });
          seq += 1;
        }
      }

      fileCount += 1;
    },

    summary() {
      return {
        file_count: fileCount,
        media_ref_count: mediaRefCount,
      };
    },
  };
}
