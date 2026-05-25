# CALLISTO

CALLISTO 是一个面向本地 LLM 智能体的运行时安全防护与行为审计工具。系统部署在智能体规划器与工具执行器之间，对候选工具调用进行规则检测、行为指纹比对、告警排序和熔断控制，帮助开发者在单机环境中发现越权调用、数据外传、危险命令、状态污染和异常调用序列。

本仓库整理为可直接上传 GitHub 的单机版开源项目，默认不连接云端服务，不上传审计数据。

## 核心安全功能

- ContentSafety 规则检测：识别凭据泄露、危险 shell、敏感文件访问、SSRF、外联外传、持久化污染等风险。
- CSBF 行为指纹：基于历史会话构建行为基线，检测偏离正常工作流的工具调用序列。
- 智能体行为审计：记录候选工具调用、风险来源、触发证据和熔断状态。
- 风险告警与熔断：对高危行为进行分级、排序、去重和本地熔断。
- 日志脱敏：对 token、password、secret、private key 等敏感字段做本地脱敏后再进入 UI 和持久化文件。
- 本地控制台：提供项目新建、防护配置、行为审计、日志查看、风险告警和报表导出流程。

## 运行环境

- Python 3.10+
- macOS、Windows、Linux
- 单机运行，无需数据库和外部云服务

## 快速开始

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m callisto --host 127.0.0.1 --port 8765
```

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m callisto --host 127.0.0.1 --port 8765
```

打开浏览器访问：

```text
http://127.0.0.1:8765/
```

也可以使用脚本：

- macOS/Linux: `scripts/start.sh`
- Windows: `scripts/start.bat`

## 使用流程

1. 项目新建：填写项目名称和智能体标识。
2. 防护配置：确认 ContentSafety、CSBF、熔断和脱敏策略已启用。
3. 行为审计：输入或接入候选工具调用 JSON。
4. 风险告警：查看风险等级、检测模块、分数和脱敏证据。
5. 报表导出：导出本地 JSON 报表用于审计归档。

## 功能截图占位

截图可放入 `docs/assets/`：

- `docs/assets/overview.png`：安全概览
- `docs/assets/audit.png`：行为审计
- `docs/assets/alerts.png`：风险告警

## 开发者说明

核心包结构：

```text
callisto/
  collector/      工具调用事件模型与日志解析
  detection/      CRS、CSBF、MA-BOCPD、注入检测
  features/       时间、结构、语义特征
  response/       告警排序、熔断、解释器
  web/            本地控制台静态资源
  desktop.py      本地单机服务入口
```

运行测试：

```bash
python -m pytest
```

## 开源声明与禁止滥用

CALLISTO 仅用于授权环境下的智能体安全防护、审计、研究和教学。禁止将本项目用于未授权入侵、规避安全控制、窃取数据、投放恶意代码或攻击第三方系统。使用者应遵守当地法律法规和目标系统授权边界。

## 许可证

本项目使用 MIT License，详见 [LICENSE](LICENSE)。
