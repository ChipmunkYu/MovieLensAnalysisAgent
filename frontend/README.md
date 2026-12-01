# MovieLens 数据治理前端

React + TypeScript + Vite 单页应用，用于提交自然语言治理任务、轮询任务进度，并展示五维评分、清洗摘要、结果文件与默认规则。

界面采用满高对话工作区：请求、状态和必要摘要显示在中央对话流；详细五维对比、结果文件、规则与报告按真实任务数据组织在右侧可收缩资源树中。桌面端资源面板固定在右侧，小屏幕显示为可关闭抽屉。文件节点直接打开后端提供的 artifact 地址，文件夹节点仅控制层级展开。

## 启动

```bash
npm install
cp .env.example .env
npm run dev
```

Windows PowerShell 可使用 `Copy-Item .env.example .env`。生产构建：

```bash
npm run build
```

## 环境变量

`VITE_API_BASE_URL` 为后端地址，例如 `http://localhost:8000`。开发时留空即可：Vite 会把 `/api` 转发到 `http://127.0.0.1:8000`。生产部署需由网关转发，或显式设置后端地址。

## 知识图谱与对话实验

保持 API 和 `python -m backend.worker` 运行。顶部状态栏展示真实图谱状态，可填入“构建知识图谱”指令，或打开图谱浏览器。

- 首页选择问题会填入输入框，修改后发送；例如“为用户 4277 推荐10部电影，排除恐怖片”“发现电影社区，5个社区”“分析电影节点重要性，主题 Drama”。推荐用户需在当前训练图谱中且有至少 5 条高分历史。图谱就绪后预设问题会使用真实活跃用户。
- 图谱浏览可选择实体类型，按用户 ID、电影 ID/标题或类型定位；点击节点查看属性，点击关系查看评分、时间和来源。双击节点或点击“展开关联”加载真实邻域。当前局部视图有节点上限，支持平移、缩放和最低评分过滤。
- 三类任务通过 Agent 创建，Worker 执行，结果在原对话轮次自动更新；推荐展示路径依据、社区展示真实投影子图，链接分析说明分数含义。继续发送完整指令会创建新实验。
- 可以导出本次记录、下载实际结果文件。离线评价尚未生成时明确显示未生成，不展示模拟准确率。

浏览器契约测试（测试接口仅在脚本中隔离，不会注入产品）：安装临时 `playwright` 后，在开发服务端口 5174 运行时执行 `node ../scripts/test_graph_ui.mjs`。测试使用本机 Chrome。

## 接口流程

1. 向 `POST /api/agent/messages` 发送 `{ "message": "..." }`。
2. 从响应顶层的 `task_id` 查询任务；若旧服务未返回该字段，则调用使用默认输入的 `POST /api/tasks`。
3. 每 2 秒查询 `GET /api/tasks/{id}`，终态后停止轮询。
4. 成功后并行读取 `/result` 与 `/artifacts`；默认规则来自 `GET /api/rules/default`。

结果接口直接返回含 `dimensions`、`rows_before`、`rows_after`、`dispositions`、`explanation` 和 `rule_version` 的结果 DTO；分数为 0–1 时仍会自动换算为百分制。
