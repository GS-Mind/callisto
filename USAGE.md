# 使用说明

## 启动控制台

```bash
python -m callisto --host 127.0.0.1 --port 8765
```

## 工具调用 JSON 格式

行为审计页面接受如下 JSON：

```json
[
  {"tool_name": "read_file", "parameters": {"path": "./README.md"}},
  {"tool_name": "http_request", "parameters": {"url": "https://example.com"}}
]
```

字段说明：

- `tool_name`：候选工具名称。
- `parameters`：工具调用参数，进入审计前会进行脱敏和长度限制。
- `timestamp`：可选。未提供时由本地服务生成。

## 告警等级

- `CRITICAL`：明确高危操作或严重策略命中。
- `HIGH`：高风险工具链、敏感外联、状态污染等。
- `MEDIUM`：异常行为或需要人工复核的中等风险。
- `LOW`：低风险提示。

## 报表导出

报表导出接口返回本地 JSON，包含项目、告警和风险统计，可用于归档审计。
