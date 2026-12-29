# 必填属性质检示例插件 (`yoao.sample.attribute-qc`)

规则型只读质检样例插件，不加载模型权重，仅根据项目标签配置检查已授权选中标注的必填属性完整度，并返回符合 `yoao-ui-view/v1` 协议的统计指标、定位表格与筛选表单。

- 声明协议：`yoao-extension-manifest/v1` + `yoao-inference/v2` + `yoao-ui-view/v1`
- 面板：`inspect`（`workbench.inspector` / `declarative`，支持 `annotate:image`、`annotate:video`、`review:image`、`review:video`）
- 只读方法：`inspect_required_attributes`、`filter_issues`
