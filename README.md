<div align="center">

<img src="assets/header.svg" width="100%" alt="Austin Wang · AI 产品经理 · AI 解决方案与销售" />

<a href="mailto:13701813467@163.com"><img src="https://img.shields.io/badge/邮箱-13701813467%40163.com-0EA5E9?style=flat-square&logo=maildotru&logoColor=white" alt="邮箱" /></a>
<img src="https://img.shields.io/badge/求职方向-AI%20产品经理%20%7C%20AI%20销售%2F售前-22C55E?style=flat-square" alt="求职方向：AI 产品经理、AI 销售/售前" />
<img src="https://img.shields.io/badge/2027%20届-华东师范大学硕士-8B5CF6?style=flat-square" alt="2027 届 华东师范大学硕士" />
<a href="https://github.com/wanghaorui413-stack?tab=repositories"><img src="https://img.shields.io/badge/全部项目-→-1E293B?style=flat-square&logo=github" alt="全部项目" /></a>

<br/>

**我把大模型做成能放心用的小产品：模型负责理解，规则负责兜底，人做最后确认。**

</div>

## 👋 你好，我是 Austin

华东师范大学物理海洋学硕士，2027 届，正在找 **AI 产品经理** 和 **AI 销售 / 售前** 的工作。

我的习惯是遇到麻烦就给自己做个工具：秋招邮件太乱，就做了一个会读招聘邮件、自动排日程的桌面工作台；规划旅行总被"好玩但超预算"的方案坑，就做了一个预算先行的 RAG 行程规划。这些项目都是我从需求、方案、评测到上线自用一路做下来的，开发主要借助 Claude Code 和 Codex。

做科研（海洋遥感、叶绿素浓度反演）给我留下的习惯是：**先想清楚怎么验证，再说效果好不好。**

## 🧭 我怎么做 AI 产品

<table>
  <tr>
    <td width="33%" valign="top">
      <h4>🎯 从真实痛点出发</h4>
      先自己当用户。招聘邮件里的时间写法有多乱、哪些邮件根本不该进日程，都是翻了自己的邮箱、归类后才确定方案的。
    </td>
    <td width="33%" valign="top">
      <h4>🛡️ 让模型可控</h4>
      用结构化输出约束模型；要求它引用原文，程序再核对原文确实存在；拿不准的交给人确认，不直接写进结果。
    </td>
    <td width="33%" valign="top">
      <h4>📏 用评测说话</h4>
      上线前先写评测集和指标：旅行规划 24 个合成场景，招聘邮件按字段打分。没通过的 case 写清原因，当成下一步的需求。
    </td>
  </tr>
</table>

**做销售 / 售前，我能带来的是：** 能把模型能做什么、不能做什么讲清楚；能把客户的流程拆成"哪一步交给模型、哪一步要规则和人"；也会用成本、毛利这些业务账来讲价值（见下面的拾货电商工作台）。

## 🚀 项目一览

| 项目 | 解决什么问题 | AI / 产品上的关键做法 | 证据 |
| --- | --- | --- | --- |
| 🗓️ [Self Work Station](https://github.com/wanghaorui413-stack/self-work-station) | 秋招邮件太多，面试和测评容易漏 | 大模型抽取 + 原文核验 + 人工确认；分层排程 | 本人每天在用，61 项自动化测试全部通过 |
| 🧳 [AI Trip Planner](https://github.com/wanghaorui413-stack/ai-trip-planner) | 通用大模型给的行程常常超预算 | RAG 只补推荐理由，预算和排序交给规则 | [PRD](https://github.com/wanghaorui413-stack/ai-trip-planner/blob/main/docs/PRD.md) + [评测](https://github.com/wanghaorui413-stack/ai-trip-planner/blob/main/docs/EVALUATION.md)：24 个场景过 20 个 |
| 🛒 [拾货 · 商家工作台](https://github.com/wanghaorui413-stack/ecommerce-workbench) | 个人卖家选品、算利润全靠脑子和表格 | 先写需求和规格，拆 issue 迭代；利润口径写清楚 | [规格](https://github.com/wanghaorui413-stack/ecommerce-workbench/blob/integration/ecommerce-v1/docs/spec.md) + [验收报告](https://github.com/wanghaorui413-stack/ecommerce-workbench/blob/integration/ecommerce-v1/docs/validation-report.md)：49 项测试通过 |
| ⌨️ [TypeAhead](https://github.com/wanghaorui413-stack/ielts-type-lab) | 雅思机考写作打字慢 | 限时写作 + 跟打 + 闯关；埋点统计功能使用 | 无需账号，打开即练 |
| 🖐️ [Gesture Memory Gallery](https://github.com/wanghaorui413-stack/gesture-memory-gallery) | 想送一份能"玩"的照片礼物 | 浏览器内手势识别，打包成单个 HTML | 单个 HTML 文件交付，双击即开 |
| 🌊 [Chlorophyll Lab](projects/chlorophyll-lab) | 用卫星光谱估算水体叶绿素 | 模型比较、交叉验证、越界拦截 | 33 项测试，评估口径写明 |

## ⭐ 重点项目

### 🗓️ [Self Work Station](https://github.com/wanghaorui413-stack/self-work-station) · 会读招聘邮件的求职工作台

<table>
  <tr>
    <td width="50%"><img src="https://raw.githubusercontent.com/wanghaorui413-stack/self-work-station/main/docs/screenshots/01-today.png" alt="今天：招聘事项先占时间，剩下的分给各个方向" /></td>
    <td width="50%"><img src="https://raw.githubusercontent.com/wanghaorui413-stack/self-work-station/main/docs/screenshots/03-recruit.png" alt="招聘：邮件同步来的面试和测评" /></td>
  </tr>
</table>

- **问题：** 一边备考、做科研，一边跟进多家公司的面试和测评。邀约散在邮件里，时间写法五花八门（"收到后 72 小时内""下周另行通知"），规则匹配抓不准。
- **方案：** 每天定时读两次招聘邮件，用大模型的结构化输出抽成事项。模型偶尔会编时间，所以要求它摘抄原文，程序核对原文确实在邮件里；时间含糊的不进日程，标出来让我确认。排程上，面试连同准备和路程先占位，测评排进截止前最早的空档，剩下的时间按"最低保障 + 权重"分给长期目标。
- **取舍：** 数据只存本机；对比过日历订阅、云端中转后，选了"定时任务 + 本地桌面程序"。对外开放前还差隐私脱敏、邮箱授权和多用户隔离，这些写在了路线图里。

`Electron` `Node.js` `Claude API` `结构化输出` `评测集`

<sub>截图用的是演示数据，公司名都是虚构的。</sub>

### 🧳 [AI Trip Planner](https://github.com/wanghaorui413-stack/ai-trip-planner) · 预算先行的 RAG 行程规划

<table>
  <tr>
    <td width="50%"><img src="https://raw.githubusercontent.com/wanghaorui413-stack/ai-trip-planner/main/assets/screenshots/home.png" alt="填写目的地、预算和偏好" /></td>
    <td width="50%"><img src="https://raw.githubusercontent.com/wanghaorui413-stack/ai-trip-planner/main/assets/screenshots/results.png" alt="多套行程方案对比" /></td>
  </tr>
</table>

- **问题：** 让通用大模型排行程，经常得到"好玩但超预算"的方案，用户还得自己算钱。
- **方案：** 把目的地、预算、天数、同行人转成结构化约束。RAG 只负责补充推荐理由，预算核算、每日负载、必去 / 避开地点和排序都交给规则；检索不可用时自动降级。
- **评测：** 按预算适配、偏好匹配、字段完整、每日负载四项打分。24 个合成场景通过 20 个，平均 0.943；没过的 4 个都是"体验优先"方案超预算不到 5%，已列为下一步要修的问题。

`Python` `FastAPI` `Streamlit` `FAISS` `LangChain` `Docker`

<sub>目前用的是 mock 数据，评测结果不代表真实用户表现。</sub>

### 🛒 [拾货 · 商家工作台](https://github.com/wanghaorui413-stack/ecommerce-workbench) · 按产品流程做出来的电商工具

<table>
  <tr>
    <td width="50%"><img src="https://raw.githubusercontent.com/wanghaorui413-stack/ecommerce-workbench/integration/ecommerce-v1/docs/screenshots/overview.png" alt="经营概览：待办事项" /></td>
    <td width="50%"><img src="https://raw.githubusercontent.com/wanghaorui413-stack/ecommerce-workbench/integration/ecommerce-v1/docs/screenshots/products.png" alt="选品库：预计利润与利润率" /></td>
  </tr>
</table>

- **问题：** 刚开始做电商的个人卖家，选品、算成本、记订单都散在表格里，"这件到底赚不赚钱"说不清。
- **过程：** 先把需求讨论写成[产品简报](https://github.com/wanghaorui413-stack/ecommerce-workbench/blob/integration/ecommerce-v1/docs/product-brief.md)和[规格](https://github.com/wanghaorui413-stack/ecommerce-workbench/blob/integration/ecommerce-v1/docs/spec.md)，明确首版不做什么（平台采集、自动发货、多用户）；再拆成 9 个任务 Issue，逐个分支实现，合并前做独立审查。
- **口径：** 预计单件利润扣除进货、运费、包装、平台和推广费用；成本没填全就只显示"暂估"，不把未知当成零。导入先预览、逐行报错，全部通过才整批写入。
- **验收：** 17 个测试文件、49 项测试通过，类型检查和构建通过；没在真实浏览器里测完的上传流程，报告里如实标为未通过。

`React` `TypeScript` `Vite` `Vitest`

<sub>截图是"体验示例"模式下的演示数据。</sub>

## 🧩 其他作品

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://github.com/wanghaorui413-stack/ielts-type-lab"><img src="https://raw.githubusercontent.com/wanghaorui413-stack/ielts-type-lab/main/docs/screenshots/essay.png" alt="TypeAhead 限时作文" /></a>
      <p><a href="https://github.com/wanghaorui413-stack/ielts-type-lab"><b>⌨️ TypeAhead · 雅思机考打字训练</b></a><br />限时作文、英文跟打和三关打字挑战，实时显示词数和速度。加了匿名反馈和使用埋点，按北京时间统计浏览、开始和完成练习的次数，用来判断哪个功能真的有人用。</p>
    </td>
    <td width="50%" valign="top">
      <a href="https://github.com/wanghaorui413-stack/gesture-memory-gallery"><img src="https://raw.githubusercontent.com/wanghaorui413-stack/gesture-memory-gallery/main/docs/assets/preview-desktop.png" alt="手势 3D 相册" /></a>
      <p><a href="https://github.com/wanghaorui413-stack/gesture-memory-gallery"><b>🖐️ 手势驱动的 3D 记忆相册</b></a><br />给妹妹做的生日礼物：张开手照片散开，握拳收回，捏合放大。按掌宽定阈值、连续几帧确认才算手势，减少误触；没摄像头也能点按钮操作。</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://github.com/wanghaorui413-stack/IELTS-Writing"><img src="https://raw.githubusercontent.com/wanghaorui413-stack/IELTS-Writing/main/assets/screenshots/01-dashboard.png" alt="IELTS Writing Coach" /></a>
      <p><a href="https://github.com/wanghaorui413-stack/IELTS-Writing"><b>✍️ IELTS Writing Coach</b></a><br />选题、写前提纲、限时写作和自查放在一个页面，写的时候就能看到连接词和常见语法错误的提醒。</p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/chlorophyll-preview.png" alt="Sentinel-2 叶绿素浓度估计" />
      <p><a href="projects/chlorophyll-lab"><b>🌊 Chlorophyll Lab · 科研项目</b></a><br />在 3,385 条实测光谱上比较 MLP、1D CNN 和随机森林。分组交叉验证暴露出神经网络会严重外推，于是加了越界拦截；卫星流程把汉江有效像元从 124 个提到 4,775 个。</p>
    </td>
  </tr>
</table>

还有一个 [循序](https://github.com/wanghaorui413-stack/routine-flow)：按每天 / 工作日 / 自选星期自动出现的重复任务清单，不用账号，数据可导出备份。

## 🛠️ 我怎么用 AI 做开发

需求和规格先写成文档，拆成 issue，再让 Claude Code / Codex 分支实现；每个功能配自动化测试，合并前做独立审查。我负责判断需求、看懂并改 AI 写的代码、决定取舍，重要决定记在 ADR 和术语表里。

<p>
  <img src="https://img.shields.io/badge/Claude%20Code-D97757?style=for-the-badge&logo=anthropic&logoColor=white" alt="Claude Code" />
  <img src="https://img.shields.io/badge/Codex-412991?style=for-the-badge&logo=openai&logoColor=white" alt="Codex" />
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white" alt="LangChain" />
  <img src="https://img.shields.io/badge/FAISS-0467DF?style=for-the-badge&logo=meta&logoColor=white" alt="FAISS" />
  <img src="https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black" alt="JavaScript" />
  <img src="https://img.shields.io/badge/Electron-47848F?style=for-the-badge&logo=electron&logoColor=white" alt="Electron" />
  <img src="https://img.shields.io/badge/Three.js-000000?style=for-the-badge&logo=threedotjs&logoColor=white" alt="Three.js" />
  <img src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker" />
</p>

## 🐍 贡献轨迹

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wanghaorui413-stack/wanghaorui413-stack/gh-pages/github-contribution-grid-snake-dark.svg" />
  <img src="https://raw.githubusercontent.com/wanghaorui413-stack/wanghaorui413-stack/gh-pages/github-contribution-grid-snake.svg" width="100%" alt="贡献图贪吃蛇动画" />
</picture>

## 📫 联系我

如果你在招 AI 产品经理或 AI 销售 / 售前，或者想聊聊上面哪个项目，欢迎发邮件：**[13701813467@163.com](mailto:13701813467@163.com)**

<img src="assets/footer.svg" width="100%" alt="" />
