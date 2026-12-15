# GitHub Primer Theme Plugin

English | [简体中文](README.zh-CN.md) | [Installation Guide](INSTALL.md)

`yoao.theme.github` provides an official GitHub Primer Light and Dark declarative theme for YOAO under `yoao-theme/v1`. It overrides only `--sc-*` semantic UI tokens and never alters workbench annotation class colors for images, videos, or 3D point clouds.

## Highlights

- **Dual Light and Dark palettes**: Ships GitHub Primer Light (background `#ffffff`, card `#f6f8fa`, primary `#0969da`) and GitHub Primer Dark (background `#0d1117`, card `#161b22`, primary `#1f6feb`, focus ring `#58a6ff`), switching automatically with the app appearance.
- **WCAG 2.2 AA contrast**: Body text, muted metadata, primary controls, and input borders meet AA contrast requirements across both modes.
- **Personal zero-script isolation**: Pure JSON token overrides validated by the `yoao-theme/v1` allowlist, saved per account without affecting teammates.

## License

Licensed under [MIT](../../../LICENSE).
