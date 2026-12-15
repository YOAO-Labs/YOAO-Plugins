# GitHub Primer 主题插件

[English](README.md) | 简体中文 | [安装指南](INSTALL.zh-CN.md)

`yoao.theme.github` 为 YOAO 标注平台提供官方维护的 GitHub Primer 亮色与暗色双模声明式主题，遵循 `yoao-theme/v1` 协议。它仅覆写 `--sc-*` 语义界面令牌，不会修改工作台图像、视频与 3D 点云的标注类别色。

## 特性

- **原生明暗双色**：同时提供 GitHub Primer Light（背景 `#ffffff`、卡片 `#f6f8fa`、主色 `#0969da`）与 GitHub Primer Dark（背景 `#0d1117`、卡片 `#161b22`、主色 `#1f6feb`、焦点环 `#58a6ff`），自动跟随系统或平台外观切换。
- **WCAG 2.2 AA 对比度**：正文、次级元数据、主操作控件与输入边界在明暗双模下均满足 AA 对比度要求。
- **个人零脚本隔离**：纯 JSON 令牌覆写并通过 `yoao-theme/v1` 白名单校验，仅写入当前账号偏好，不影响团队其他成员。

## 许可证

采用 [MIT](../../../LICENSE) 许可证。
