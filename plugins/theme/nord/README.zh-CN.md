# Nord Arctic 主题插件

[English](README.md) | 简体中文 | [安装指南](INSTALL.zh-CN.md)

`yoao.theme.nord` 为 YOAO 标注平台提供 Nord Snow Storm（亮色）与 Polar Night（暗色）极地蓝灰双模声明式主题，遵循 `yoao-theme/v1` 协议。它仅覆写 `--sc-*` 语义界面令牌，不会修改工作台图像、视频与 3D 点云的标注类别色。

## 特性

- **Snow Storm 与 Polar Night 双色**：同时提供 Nord Snow Storm 亮色（背景 `#eceff4`、卡片 `#f8fafc`、主色 `#4c6b94`、焦点环 `#5e81ac`）与 Polar Night 暗色（背景 `#242933`、卡片 `#2e3440`、主色与焦点环 `#88c0d0`），自动跟随系统或平台外观切换。
- **WCAG 2.2 AA 对比度**：正文、次级元数据、主操作控件与输入边界在明暗双模下均满足 AA 对比度要求。
- **个人零脚本隔离**：纯 JSON 令牌覆写并通过 `yoao-theme/v1` 白名单校验，仅写入当前账号偏好，不影响团队其他成员。

## 许可证

采用 [MIT](../../../LICENSE) 许可证。
