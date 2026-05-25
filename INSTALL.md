# 安装部署

## 本地源码运行

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m callisto
```

Windows:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m callisto
```

## 安装为命令

```bash
pip install -e .
callisto --host 127.0.0.1 --port 8765
```

## 本地数据位置

CALLISTO 单机版状态文件保存到：

```text
~/.callisto/projects.json
~/.callisto/alerts.json
```

文件默认使用本机权限保存，不上传云端。
