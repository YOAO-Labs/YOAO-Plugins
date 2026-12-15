# Catppuccin 主题安装与启用

[English](INSTALL.md) | 简体中文 | [插件介绍](README.zh-CN.md)

## 在插件市场中启用

1. 在 YOAO 中打开**插件市场**，在主题插件分类下找到 **Catppuccin**（`yoao.theme.catppuccin`）。
2. 点击**启用**即可将主题应用到当前账号。切换应用亮色或暗色外观时，YOAO 会自动切换对应的主题令牌。
3. 可随时在**插件市场**或个人外观偏好中停用本主题或切换为其他主题。

## 通过 URL 导入

如果当前实例目录尚未收录该插件，请打开**插件市场**，选择**通过 URL 导入**并输入以下仓库目录地址：

```text
https://github.com/YOAO-Labs/YOAO-Plugins/tree/main/plugins/theme/catppuccin
```

YOAO 会拉取 `manifest.json` 与 `tokens.json`，按 `yoao-theme/v1` 规则校验所有 `--sc-*` 令牌键名，随后即可在当前账号中启用。

## 作用域与安全边界

- **纯声明式数据（`execution: "data"`）**：仅包含 `tokens.json` 中的纯 CSS `--sc-*` 令牌、`manifest.json` 与图标资源，不执行任何脚本或服务端进程。
- **令牌白名单**：通过 `yoao-theme/v1` 白名单校验，仅覆写 `--sc-*` 语义界面令牌，不改动工作台标注类别颜色。
- **个人偏好与无损回退**：启用状态仅保存于当前账号偏好且无需管理员审批，停用插件后无损回退至 YOAO 默认系统主题。
