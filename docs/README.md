# 文档总地图（按你的身份一键直达）

为了让你既能 **5 分钟看懂上手**，又能在需要时 **查到每一行配置、每一个字段和全部实验证据**，本项目文档分为 **4 个互不干扰的层级**：

---

## 第 1 层：5 分钟小白入门（零公式、全大白话）
适合刚接触音视频语音分离的新人，按顺序读完只需 15 分钟：
1. [**01｜这个工具帮你干嘛？**](getting-started/01_what_is_this.md) —— 用火锅店/会议室类比讲透“为什么分洗菜提纯和炒菜混音两步”
2. [**02｜跟着一条 10 秒视频走完全流程**](getting-started/02_walkthrough_one_clip.md) —— 最直观的定海神针案例：从原始访谈视频到最终训练考题
3. [**03｜30 分钟从零跑通实战**](getting-started/03_quickstart_30min.md) —— 装环境 → 提纯 20 条视频 → 打开 HTML 试听 → 喂给 PyTorch

## 第 2 层：上手实操手册 Cookbook（复制粘贴就能跑）
准备真的用它造训练集、造测试集、连训练代码时直接翻这里：
1. [**01｜用你自己的视频造训练集**](cookbook/01_curate_your_videos.md) —— 普通 MP4 文件夹 / 长会议录像 / CANDOR / RoomReader / JSONL / AVSpeech 冷库 6 套配方
2. [**02｜造一份防泄漏、可复现的测试集**](cookbook/02_build_eval_benchmark.md) —— 跨库说话人防泄漏 + 6 大分桶固化基准 + 真实对话测试集 + 成绩单解读
3. [**03｜一键数据体检与试听验收**](cookbook/03_visual_audit_and_listening.md) —— 用 `avtse-inspect-html` 看图听音 + 小白 5 步验收清单
4. [**04｜完整接入 PyTorch 训练框架**](cookbook/04_connect_to_training.md) —— 含官方 `load_curated_asset_pool()` 加载器、双流视觉与静音感知损失完整可运行代码
5. [**05｜常见报错急诊与高频提问 FAQ**](cookbook/05_troubleshooting_faq.md) —— 留存率 25–40% 正常吗？说话人不足怎么办？为什么叫 `shm` 却不让放内存盘？

## 第 3 层：核心原理图解（先人话例子，公式折叠在下面）
想调参数、想搞懂背后为什么这么设计，看这一层：
0. [**00｜《小白黑话翻译词典》**](concepts/00_glossary.md) —— 50+ 专业缩写一句话生活翻译（含 3 个容易看岔的历史命名对照）
1. [**01｜为什么网上的视频不能直接拿来训练？**](concepts/01_why_raw_videos_fail.md) —— 切镜、配音、串音、音乐、粗暴降噪破坏波形相位
2. [**02｜离线提纯引擎怎么当“质检员”？**](concepts/02_how_curation_works.md) —— 4 位流水线质检员 + 4 级安检门 + 为什么保留自然房间混响 + 2026 Omni 大模型灰区裁判
3. [**03｜在线混音器怎么当“出题老师”？**](concepts/03_how_dynamic_mixing_works.md) —— `SS/SQ/QS/QQ` 四态拼装、统一保留自然混响、防双重混响门、锁定后遮挡与 5 大防作弊机关
4. [**04｜训练怎么打分才不作弊？**](concepts/04_loss_and_metrics_explained.md) —— 静音感知损失、防切字静音开关、-30 dB 防全零骗分与双向防视觉旁路

## 第 4 层：开发者参考手册 & 历史演进归档（查字典）
- **现行开发者参考（单一事实来源）**：
  - [系统架构、目录树与测试基线](reference/architecture_and_codebase.md)
  - [全量 CLI 命令与核心 Python API 参考](reference/cli_and_api_reference.md)
  - [全量 YAML 配置参数字典](reference/config_reference.md)
  - [输出文件隔离协议、`.npz`、48 列 Parquet 与 `.done.json` 数据契约](reference/data_schema.md)
  - [双卡 A800 生产运维、多卡并发调度与存储红线](reference/a800_production_ops.md)
- **历史演进与深度审计归档**：
  - [v1.0 → v2.2 演进史、五大根因修复与留存率实测审计](archive/v1_to_v2p1_evolution_and_retention_audit.md)
  - [全代码库缺陷审计修复台账](archive/codebase_audit_21_fixes.md)
  - [2022–2026 前沿文献与 2026 多模态 Omni 大模型调研综述](archive/literature_review_2022_2026.md)
