# 小红书双账号自媒体运营工作台（云端自动更新版）

本套代码包实现 **方案 B**：使用 **GitHub + GitHub Actions（免费定时任务）+ Gemini API + GitHub Pages（免费固定 HTTPS 网址）**，每天 **北京时间上午 10:00（UTC 02:00）** 自动更新 `data.json`（48小时热点、双账号爆款拆解模板、6篇严格 <=20 字标题的完整初稿）。

你打开固定网址时，前端会自动拉取最新 `data.json` 并与本地浏览器 `localStorage` 做 **无损合并**：
- 仅按 `id` 追加新的热点、拆解和初稿；
- **绝不覆盖** 你手动修改的粉丝数、已使用/未使用状态、星标收藏、内容看板进度、商单/橱窗台账、周度复盘以及导入的小红书官方 8 表 Excel 批次数据。

## 文件清单

- `index.html`：工作台前端（含 9 大板块、20 字标题实时角标、自动同步引擎与手动「同步云端数据」按钮）
- `data.json`：初始化数据包（含 `2026-12-23` 与 `2026-12-24` 共 12 篇合规初稿、热点与拆解模板）
- `scripts/update_daily_data.py`：每日抓取公开资讯并调用 Gemini API 生成内容、严格校验标题 <=20 字的 Python 脚本
- `.github/workflows/daily_update.yml`：GitHub Actions 定时任务（每天 `02:00 UTC` = 北京时间 `10:00` 自动运行，也支持手动点运行测试）
- `README.md`：本说明文档

## 你只需完成的 3 步授权配置

### 第 1 步：创建 GitHub 仓库并上传解压后的文件

1. 登录 [GitHub](https://github.com)（没有账号可免费注册）。
2. 点击右上角 `+` -> `New repository`，仓库名填例如 `xhs-workbench`，勾选 `Public`（免费账号开启 GitHub Pages 建议用公开仓库；如果介意内容公开，可关闭 Pages 改用私有仓库 + Vercel/Cloudflare Pages），点击 `Create repository`。
3. 在新仓库页面点击 `uploading an existing file`，把解压后文件夹里的 **所有文件和子文件夹**（注意必须包含隐藏目录 `.github/workflows/daily_update.yml`）拖拽上传，点击 `Commit changes`。
   - 提示：如果 Windows/macOS 直接拖拽漏掉了 `.github` 目录，可在仓库点 `Add file` -> `Create new file`，输入路径 `.github/workflows/daily_update.yml` 并粘贴文件内容保存。

### 第 2 步：配置 Gemini API Key（加密变量）

1. 打开 [Google AI Studio](https://aistudio.google.com/apikey)，登录 Google 账号后点击 `Create API key`，复制生成的 Key。
2. 回到你的 GitHub 仓库，依次点击：`Settings` -> `Secrets and variables` -> `Actions` -> `New repository secret`。
3. `Name` 严格填写：`GEMINI_API_KEY`
4. `Secret` 粘贴刚才复制的 Key，点击 `Add secret`。

### 第 3 步：开启 GitHub Pages 获取永久固定网址

1. 在仓库页面依次点击：`Settings` -> `Pages`。
2. 在 `Build and deployment` 下的 `Source` 选择 `Deploy from a branch`。
3. `Branch` 选择 `main`，目录选择 `/ (root)`，点击 `Save`。
4. 等待约 1 分钟刷新页面，上方会出现永久 HTTPS 网址，格式为：`https://你的用户名.github.io/xhs-workbench/`。收藏到手机和电脑桌面即可每天直接打开。

## 如何立刻测试自动更新？

1. 进入仓库的 `Actions` 标签页，点击左侧 `Daily XHS Workbench Update`。
2. 点击右侧 `Run workflow` -> `Run workflow`，等待约 30-60 秒看到绿色对勾。
3. 打开你的 GitHub Pages 网址，点击左侧栏 **「同步云端数据」** 或直接刷新网页，查看侧边栏状态是否变为最新 `云端同步：YYYY-MM-DD HH:MM CST`。

## 重要说明（公开资讯 vs 小红书接口）

- 小红书官方没有面向个人开发者的免费实时热点 API。
- 本脚本不会进行任何违规账号登录抓取，而是从稳定的公开中文 RSS 资讯源（如 36氪、少数派、人民网社会、中新网生活，单源超时会自动降级跳过）提取当日线索，再结合节气与赛道定位交由 Gemini API 梳理成可执行的热点、7 项爆款拆解模板与 6 篇完整初稿。
- 若你把 `index.html` 直接双击在本地电脑以 `file://` 打开，浏览器安全策略会阻止 `fetch('./data.json')`，此时页面会自动显示 **`离线模式（本地数据）`**，不影响原有全部功能与本地保存。
