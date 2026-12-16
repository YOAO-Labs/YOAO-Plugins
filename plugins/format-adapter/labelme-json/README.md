# LabelMe JSON Format Adapter Plugin

English | [简体中文](README.zh-CN.md) | [Installation Guide](INSTALL.md)

`yoao.format.labelme-json` (`format_id: "labelme-json"`, version `2.0.0`) is a zero-dependency Node.js (`>=20`) ESM format adapter plugin implementing `yoao-format-adapter/v2` and `yoao-extension-manifest/v1`.

It translates between LabelMe JSON files and canonical YOAO annotations without holding database credentials, user JWTs, or platform secrets, and requires no outbound network access.

## Capabilities and endpoints

- **Extension point and protocol**: `format_adapter` (`yoao-format-adapter/v2`)
- **Group**: `labelme` (`LabelMe` — LabelMe JSON desktop annotation format)
- **Capabilities**: `import`, `export`
- **Media types**: `image`
- **Supported geometries**:
  - `import`: accepts `.json` (`import.accept: [".json"]`); converts LabelMe `rectangle` (2 points) to `bbox` and `polygon` (3 or more points) to `polygon` with normalized `[0, 1]` coordinates and explicit label mapping. Accepts a single JSON object or an array of objects (request body limit `16 MiB`).
  - `export`: renders YOAO `bbox` and `polygon` tasks into LabelMe JSON (`version: "5.0.0"`, `imageData: null`), with optional host-packaged original images via `media_layout`.
- **Import options (`import.options`)**: `ignore_unsupported_shapes` (boolean, default `true`) skips shapes other than `rectangle` and `polygon` with warnings; set to `false` to reject them.
- **Export options (`export.options`)**: `include_images` (boolean, default `false`) emits `media_layout` entries at `images/<stem>.<ext>` and sets each JSON's `imagePath` to the matching relative path so LabelMe desktop opens the bundled image directly.

| Endpoint | Auth | Description |
| --- | --- | --- |
| `GET /health` | None | Liveness probe returning `{"status": "ok"}` |
| `GET /setup` | Bearer token | Returns v2 adapter metadata, group info, capabilities, and directional `import`/`export` specs |
| `POST /import/parse` | Bearer token | Parses base64-encoded LabelMe JSON into YOAO annotations (`yoao-format-adapter/v2`) |
| `POST /export/render` | Bearer token | Renders YOAO tasks into base64-encoded LabelMe JSON `files` and optional `media_layout` (`yoao-format-adapter/v2`) |

## License

Licensed under [MIT](../../../LICENSE).
