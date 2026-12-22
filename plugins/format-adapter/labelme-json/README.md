# LabelMe JSON Format Adapter Plugin

English | [简体中文](README.zh-CN.md) | [Installation Guide](INSTALL.md)

`yoao.format.labelme-json` (`format_id: "labelme-json"`, version `3.0.0`) is a zero-dependency Node.js (`>=20`) ESM format adapter plugin implementing `yoao-format-adapter/stdio-v1` and `yoao-extension-manifest/v1`.

It translates between LabelMe JSON files and canonical YOAO annotations over a streaming NDJSON stdio protocol. It runs as a short-lived local subprocess managed by YOAO, needs no HTTP server, container image, auth token, or network access, and holds no platform credentials.

## Capabilities

- **Extension point and protocol**: `format_adapter` (`yoao-format-adapter/stdio-v1`)
- **Entrypoint**: `["node", "src/main.mjs"]`
- **Group**: `labelme` (`LabelMe` — LabelMe JSON desktop annotation format)
- **Capabilities**: `import`, `export`
- **Media types**: `image`
- **Supported geometries**:
  - `import`: accepts `.json` and `.ndjson` (`import.accept: [".json", ".ndjson"]`). Streams single LabelMe JSON objects, multi-item JSON arrays (`[{...}, {...}]`), and NDJSON files with bounded memory. Converts LabelMe `rectangle` (2 points) to `bbox` and `polygon` (3 or more points) to `polygon` with normalized `[0, 1]` coordinates and explicit label mapping.
  - `export`: streams YOAO `bbox` and `polygon` tasks into LabelMe JSON (`version: "5.0.0"`, `imageData: null`) without buffering the full export in memory. Files up to `256 KiB` are emitted as UTF-8 `file` frames; larger files are emitted as `256 KiB` base64 `file_chunk` frames.
- **Import options (`import.options`)**: `ignore_unsupported_shapes` (boolean, default `true`) skips shapes other than `rectangle` and `polygon` with warnings; set to `false` to reject them.
- **Export options (`export.options`)**: `include_images` (boolean, default `false`) emits `media_ref` frames targeting `images/<stem>.<ext>` and sets each JSON's `imagePath` to that relative path so LabelMe desktop opens the bundled image directly.

## Stdio protocol (`yoao-format-adapter/stdio-v1`)

The host sets `YOAO_FORMAT_INPUT_DIR`, `YOAO_FORMAT_OUTPUT_DIR`, and `YOAO_FORMAT_PACKAGE_DIR`, writes newline-delimited JSON (NDJSON) frames to `stdin`, and reads NDJSON frames from `stdout`. Diagnostics go only to `stderr`.

| Operation | Stdin frames | Stdout frames |
| --- | --- | --- |
| `parse_import` | `meta` (with relative `input_handle` inside `YOAO_FORMAT_INPUT_DIR`), then `end` | Stream of `item` frames, then `end` (`{"summary":{"item_count":N}}`) |
| `render_export` | `meta`, stream of `task` frames, then `end` | Stream of optional `media_ref` frames plus `file` or `file_chunk` frames, then `end` (`{"summary":{"file_count":F,"media_ref_count":M}}`) |

On error, the process writes `{"type":"error","code":"...","message":"..."}` to `stdout`, logs details to `stderr`, and exits with a non-zero code.

## License

Licensed under [MIT](../../../LICENSE).
