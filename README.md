# 🌸 小晴 · AI 陪伴角色

基于 FastAPI + SQLite + 大模型 API 的 **AI 女友 / 情绪陪伴** Web 应用，对应《AI 聊天机器人》开发文档的 **Phase 1 MVP 版本**。

---

## 功能清单（Phase 1 MVP）

| 功能 | 状态 |
|------|------|
| 用户注册 / 登录 | ✅ |
| 文本对话（流式输出） | ✅ |
| 稳定人设（小晴，温柔黏人风） | ✅ |
| 情绪识别（轻量关键词分类） | ✅ |
| emoji 情绪映射头像 | ✅ |
| 最近 20 轮上下文记忆 | ✅ |
| 静态记忆（生日/爱好/昵称等）| ✅ |
| 记忆查看 / 删除 | ✅ |
| 每日主动问候 | ✅ |
| 每日消息限额（防滥用） | ✅ |
| 语音输入（浏览器 Web Speech API）| ✅ |
| 聊天记录清除 | ✅ |

---

## 快速启动

### 1. 安装依赖

```bash
cd ai-companion/backend
pip install -r requirements.txt
```

### 2. 配置 API Key

```bash
cp .env.example .env
# 编辑 .env，填写你的 OPENAI_API_KEY
```

或直接设置环境变量：

```powershell
# Windows PowerShell
$env:OPENAI_API_KEY = "your-modelscope-api-key"
$env:OPENAI_API_BASE = "https://api-inference.modelscope.cn/v1"
$env:CHAT_MODEL = "Qwen/Qwen3-235B-A22B"
```

### 3. 一键启动

```bash
python start.py
```

浏览器会自动打开 `http://localhost:3000`

---

### 手动启动（分别）

```bash
# 后端
cd backend
uvicorn main:app --reload --port 8000

# 前端（新终端）
cd frontend
python -m http.server 3000
```

---

## 项目结构

```
ai-companion/
├── backend/
│   ├── main.py          # FastAPI 后端（全量）
│   └── requirements.txt
├── frontend/
│   └── index.html       # 前端单页（全量，无框架依赖）
├── data/
│   └── companion.db     # SQLite 数据库（自动创建）
├── start.py             # 一键启动脚本
├── .env.example         # 环境变量模板
└── README.md
```

---

## API 文档

后端启动后访问：`http://localhost:8000/docs`

主要接口：

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/register` | 注册 |
| POST | `/api/login` | 登录 |
| POST | `/api/chat` | 发送消息（支持 stream=true） |
| GET  | `/api/memories/{username}` | 获取记忆 |
| POST | `/api/memories/set` | 设置记忆 |
| POST | `/api/memories/delete` | 删除记忆 |
| GET  | `/api/greeting/{username}` | 获取今日问候 |
| GET  | `/api/history/{username}` | 获取历史记录 |
| GET  | `/api/usage/{username}` | 查看今日用量 |

---

## 后续规划（文档路线图）

- **Phase 2**：pgvector 长期记忆 + 摘要压缩 + 用户画像
- **Phase 3**：Edge-TTS 语音回复 + 语音模式开关
- **Phase 4**：多模态图片识别 + 表情包标签库
- **Phase 5**：多用户公开版 + 内容审核 + 管理后台

---

## 注意事项

- 本产品定位为 **AI 陪伴角色**，不伪装真人，遵守平台规则
- 聊天记录和记忆数据存储在本地 SQLite，用户可随时删除
- 默认每日消息限额 50 条，可通过环境变量 `DAILY_LIMIT` 调整
