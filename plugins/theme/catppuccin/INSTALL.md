# Catppuccin Theme Installation

English | [简体中文](INSTALL.zh-CN.md) | [Plugin Overview](README.md)

## Enabling from the Plugin Market

1. Open **Plugin Market** in YOAO and select **Catppuccin** (`yoao.theme.catppuccin`) under theme plugins.
2. Select **Enable** to apply the theme to your account. YOAO switches between Light and Dark tokens automatically when you change the app appearance.
3. Disable or switch to another theme at any time from **Plugin Market** or your appearance preferences.

## Importing via URL

If the plugin is not listed in your instance catalog, open **Plugin Market**, choose **Import from URL**, and enter this repository directory URL:

```text
https://github.com/YOAO-Labs/YOAO-Plugins/tree/main/plugins/theme/catppuccin
```

YOAO fetches `manifest.json` and `tokens.json`, validates all `--sc-*` keys against `yoao-theme/v1`, and makes the theme available to your account.

## Scope and security

- **Declarative data only (`execution: "data"`)**: Uses pure CSS `--sc-*` tokens from `tokens.json` with `manifest.json` and an icon asset, executing no scripts or server processes.
- **Token allowlist**: Passes `yoao-theme/v1` allowlist validation and overrides only `--sc-*` semantic UI tokens without changing workbench annotation class colors.
- **Per-account preference and fallback**: Saves selection to your personal account preferences without administrator approval, and disabling the plugin restores the default YOAO theme without data loss.
