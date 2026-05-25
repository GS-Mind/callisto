# CALLISTO 安全审计与修复报告

## 审计范围

- `callisto/` 核心检测库
- 本地 JSONL 解析与事件拦截逻辑
- 本地控制台服务与静态 UI
- 开源发布文件

旧实验目录、论文目录和靶场数据不进入开源发布包。

## 修复前关键风险

| 风险点 | 位置 | 影响 |
|---|---|---|
| 原始参数和返回值直接进入事件 | `collector/interceptor.py` | token、password、secret 等可能进入日志或 UI |
| 监听器异常影响业务调用 | `collector/interceptor.py` | 审计插件异常可能导致工具调用失败 |
| JSONL 无文件大小和行长度限制 | `collector/openclaw_parser.py` | 大文件或恶意长行可导致内存/CPU 消耗 |
| 指纹文件加载缺少尺寸约束 | `detection/fingerprint.py` | 恶意 JSON 可触发内存消耗 |
| 指纹写入非原子 | `detection/fingerprint.py` | 崩溃时可能留下损坏状态 |
| 主引擎未接入 ContentSafety | `engine.py` | 显式危险工具调用缺少确定性规则拦截 |
| 旧 Web 服务 CORS 宽松、路径拼接直接返回文件 | 旧 plugin web server | 不适合作为开源单机默认服务 |
| 本地开发权限文件进入源码目录 | `callisto/.claude/settings.local.json` | 含本机路径和授权命令，不应发布 |

## 修复后措施

- 新增 `callisto/security.py`，提供统一脱敏、JSON 边界、路径校验和原子写入。
- 事件拦截器仅保存脱敏后的参数和返回摘要。
- 监听器异常被隔离并记录，不阻断被包装工具的业务执行。
- JSONL 解析限制文件大小和单行长度，跳过格式错误记录并记录警告。
- 指纹加载限制文件体积、特征维度和矩阵形状；保存采用 0600 权限原子写入。
- 主引擎新增 ContentSafety 检测通道，并将命中结果转为标准 Alert。
- 新增本地-only 控制台 `callisto/desktop.py`，默认绑定 `127.0.0.1`，不启用通配 CORS。
- 删除本地 `.claude/settings.local.json`，并在 `.gitignore` 中排除本地状态、缓存和构建产物。

## 残余风险

- CALLISTO 是本地运行时防护层，不替代模型对齐、权限系统或人工审批。
- CSBF 需要使用目标环境的良性工作流进行校准。
- 对高影响操作仍建议结合业务侧 allowlist、人工确认或最小权限执行环境。
