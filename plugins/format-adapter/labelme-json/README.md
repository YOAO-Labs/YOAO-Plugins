# LabelMe JSON Format Adapter Plugin

English | [简体中文](README.zh-CN.md) | [Installation Guide](INSTALL.md)

`yoao.format.labelme-json` (`format_id: "labelme-json"`) is a zero-dependency Node.js (`>=20`) ESM format adapter plugin implementing `yoao-format-adapter/v1` and `yoao-extension-manifest/v1`.

It translates between LabelMe JSON files and canonical YOAO annotations without holding database credentials, user JWTs, or platform secrets, and requires no outbound network access.

## Capabilities and endpoints

- **Extension point and protocol**: `format_adapter` (`yoao-format-adapter/v1`)
- **Capabilities**: `import`, `export`
- **Media types**: `image`
- **Supported geometries**:
  - `import`: converts LabelMe `rectangle` (2 points) to `bbox` and `polygon` (3 or more points) to `polygon` with normalized `[0, 1]` coordinates and explicit label mapping. Accepts a single JSON object or an array of objects (request body limit `16 MiB`).
  - `export`: renders YOAO `bbox` and `polygon` tasks into LabelMe JSON (`version: "5.0.0"`, `imageData: null`).
- **Import option (`option_schema`)**: `ignore_unsupported_shapes` (boolean, default `true`) skips shapes other than `rectangle` and `polygon` with warnings; set to `false` to reject them.

| Endpoint | Auth | Description |
| --- | --- | --- |
| `GET /health` | None | Liveness probe returning `{"status": "ok"}` |
| `GET /setup` | Bearer token | Returns adapter metadata, capabilities, and `option_schema` |
| `POST /import/parse` | Bearer token | Parses base64-encoded LabelMe JSON into YOAO annotations |
| `POST /export/render` | Bearer token | Renders YOAO tasks into base64-encoded LabelMe JSON files |

## License

Licensed under [MIT](../../../LICENSE).
