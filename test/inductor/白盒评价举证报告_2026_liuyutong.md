# 2026 年度软件开发白盒评价举证报告（开发角色）

- **被评价人**：`liuyutong_bury`
- **考核角色**：开发角色（软件开发 30 / 开发者测试 10 / 软件设计 10 / 代码检视 20 / 软件文化 10 / 软件工程 5 / AI 辅助效率 10 / 附加项 5）
- **统计范围**：2026 全年（`2026-01-01` ~ `2026-12-12`，GitCode 账号记录区间 `2026-06-05` ~ `2026-12-12`），涵盖 **`Ascend/pytorch`** 与 **`Ascend/op-plugin`**（不含 `triton-ascend`）
- **配套明细表**：[白盒评价举证明细_2026_liuyutong.xlsx](file:///D:/code/BenchBoard/docs/whitebox_eval_2026/白盒评价举证明细_2026_liuyutong.xlsx)（含 5 个工作表：评分总览、已合入 47 PR 明细、待合入 14 Open PR 扫雷、代码检视原文明细、代表作与工程清单）

---

## 0. 评分总览与风险预警（开发角色）

| 维度 | 评分项 | 权重/占比 | 客观举证摘要 | 预估状态 |
|---|---|---|---|---|
| **软件开发 (30)** | 【1.1】MR 提交规范性 | 10% (3.0分) | 本人创建已合入 **46/46** PR 全部关联社区 Issue、描述规范完整、无未解决检视意见（零违规） | **满分 (100%)** |
| | 【1.2】代码量 | 30% (9.0分) | master 去重 **21 PR：+2,393 / -470（合计 2,863 行）**；全仓特性去重 **23 PR：3,057 行**；全分支合入 **47 PR：5,939 行**（阈值 2,000 行/年） | **满分 (100%)** |
| | 【1.3】代码质量 | 40% (12.0分) | 覆盖 C++/Python 运行时、Inductor/Triton-EX 编译器、13 分支安全修复、文档规范，6 组核心代表作 | **冲刺优秀 (85%~100%)** |
| | 【1.4】代码重构 | 20% (6.0分) | 2 项明确模块级重构：`!49886`（TE lowering 白名单→黑名单架构重构）+ TorchBench 社区对齐框架重构 | **模块级 ≥2 项** |
| **开发者测试 (10)** | 【2.1】测试设计 | 40% (4.0分) | 4 组体系化 DT（表驱动 41 子用例 / C++ 边界 9 用例 / RNG 编译重放 / FlexAttention）+ RFC `#5457` 测试矩阵 | **冲刺优秀 (85%~100%)** |
| | 【2.2】问题单缺陷密度 | 20% (2.0分) | QA 问题单 = **0 个**；缺陷密度 = `0.00 / KLOC < 2 / KLOC` | **满分 (100%)** |
| | 【2.3】DT 代码质量 | 40% (4.0分) | master 新增 DT **669 行**（全分支 **1,814 行**），推荐送审 `!49886`、`!41734`、`!47685` | **冲刺优秀 (85%~100%)** |
| **软件设计 (10)** | 【3.1】软件设计 | 100% (10.0分) | **4 篇 GitCode 社区开源 `[RFC]`**（`#5427` 已闭环合入、`#5455`/`#5456`/`#5457`）+ 28 篇架构/根因设计文档 | **冲刺优秀 (85%~100%)** |
| **代码检视 (20)** | 【4.1】检视意见质量 | 50% (10.0分) | **11 条深度行内 `DiffNote`** 覆盖 8 个他人 PR，零水评，直击 FP32 溢出、异步 D2H 竞态、copy 共享内存、假绿单测与 Cost Model 失效 | **强冲优秀 (Top 20%)** |
| | 【4.2】检视意见数量 | 50% (10.0分) | GitCode 统计到他人 PR 深度检视 **11 条** + `/lgtm` 等 **18 条**（总去重评论 199 条，含自身 PR/CI 指令），**明显低于 200 条/年参考线** | **需补齐/核查 H1 历史** |
| **软件文化 (10)** | 【5.1】【5.2】 | 50% / 50% | （由本人自行补充：SubCMC 活动/奖项、开发部或 SIG 宣讲赋能） | 本人自填 |
| **软件工程 (5)** | 【6.1】蓝区工程能力提升 | 100% (5.0分) | BenchBoard 三后端 582 用例自动化评测流水、版本化看板、无损冷启动编译耗时统计、12 项离线闭环 | **强烈建议申报** |
| **AI 辅助效率 (10)** | 【7.1】【7.2】 | 50% / 50% | （由本人自行补充；可结合本机已沉淀的 AI 工作流/Skill 实践） | 本人自填 |
| **附加项 (5)** | 【8.1】参与外部开源 | 100% (5.0分) | 2026 年无外部上游开源社区 PR/RFC/Committer 任职 | **0 分（无）** |

> [!WARNING]
> **提交白盒材料前两项关键动作提醒**：
> 1. **【1.1】防扣分扫雷**：当前 14 个待合入 Open PR 中有 **5 个尚未关联 Issue**（`Ascend/pytorch` [`!51579`](https://gitcode.com/Ascend/pytorch/pull/51579)、[`!51578`](https://gitcode.com/Ascend/pytorch/pull/51578)、[`!51537`](https://gitcode.com/Ascend/pytorch/pull/51537)、[`!49710`](https://gitcode.com/Ascend/pytorch/pull/49710)、[`!49709`](https://gitcode.com/Ascend/pytorch/pull/49709)）。合入前请务必补提并关联 Issue，确保 1.1 继续保持 **0 扣分（100%）**。
> 2. **【4.2】检视数量补齐**：GitCode `liuyutong_bury` 账号记录始于 `2026-06-05`，若 **2026 上半年（1~6 月）曾在 Gitee 或其他账号参与过 PR 检视**，建议把上半年检视记录合并进来；若仅计 GitCode，则截止前可补充一批高质量 PR Review 以拉升 4.2 得分。

---

## 一、软件开发（30 分）

### 【1.1】MR 提交规范性（10%）—— 满分举证

- **已合入 PR 核查结果**：
  - 本人作为 Creator 在 `Ascend/pytorch` 合入的 **46 个 PR** 逐条核查结果：
    - 关联社区 Issue：**46 / 46（100%）**，缺失 = **0**；
    - PR 描述完整性（含【合入来源】与【修改方案】）：**46 / 46（100%）**，空白描述 = **0**；
    - 未解决检视意见：**0**；
  - 另含 1 个共同作者合入 PR（[`!49886`](https://gitcode.com/Ascend/pytorch/pull/49886)，`Author: liuyutong_bury`，`Commit-by: liuyutong_bury;rmch`，`Created-by: rmch`），描述详尽且明确标注重构来源 [`!49647`](https://gitcode.com/Ascend/pytorch/pull/49647)。
- **待合入 Open PR 规范预警（共 14 个：12 个 `Ascend/pytorch` + 2 个 `Ascend/op-plugin`）**：
  - **9 个规范正常**（已关联 Issue）：`Ascend/op-plugin` [`!5529`](https://gitcode.com/Ascend/op-plugin/pull/5529) & [`!5528`](https://gitcode.com/Ascend/op-plugin/pull/5528)（关联 `#308`）；`Ascend/pytorch` [`!51027`](https://gitcode.com/Ascend/pytorch/pull/51027)（`#6724`）、[`!50953`](https://gitcode.com/Ascend/pytorch/pull/50953)（`#6618`）、[`!50759`](https://gitcode.com/Ascend/pytorch/pull/50759)（`#6725`）、[`!50499`](https://gitcode.com/Ascend/pytorch/pull/50499)（`#6528`）、[`!50285`](https://gitcode.com/Ascend/pytorch/pull/50285)（`#5605`）、[`!50284`](https://gitcode.com/Ascend/pytorch/pull/50284)（`#6726`）、[`!49193`](https://gitcode.com/Ascend/pytorch/pull/49193)（`#5920`）。
  - **5 个需合入前补挂 Issue**：[`!51579`](https://gitcode.com/Ascend/pytorch/pull/51579)、[`!51578`](https://gitcode.com/Ascend/pytorch/pull/51578)、[`!51537`](https://gitcode.com/Ascend/pytorch/pull/51537)、[`!49710`](https://gitcode.com/Ascend/pytorch/pull/49710)、[`!49709`](https://gitcode.com/Ascend/pytorch/pull/49709)。

### 【1.2】代码量（30%）—— 满分举证（参考阈值：2,000 行/年）

| 统计口径 | PR 数量 | 新增行 (`+`) | 删除行 (`-`) | 变更总行数 | 其中 DT 新增 | 其中文档新增 | 对比 2,000 行阈值 |
|---|---:|---:|---:|---:|---:|---:|---|
| **master 主线独立去重**（20 本人创建 + `!49886` 共同作者） | 21 | **2,393** | 470 | **2,863** | 669 | 97 | **143%（已超满分线）** |
| **全仓独立特性去重**（主线 21 + `v2.7.1` 独有 `!44496`/`!46317`） | 23 | **2,554** | 503 | **3,057** | 704 | 97 | **153%（已超满分线）** |
| **全部合入分支总计**（含 `v2.7.1`~`v2.15.0` 商发同步） | 47 | **4,947** | 992 | **5,939** | 1,814 | 181 | **297%** |
| **待合入 Open PR 储备**（含 `Ascend/op-plugin` `!5529`/`!5528`） | 14 | 687 | 53 | 740 | 166 | 14 | 合入后进一步增量 |

> 完整 47 个已合入 PR 逐行明细（含可点击链接、分支、行数、关联 Issue）见 Excel 工作表 `已合入PR明细(47个)`。

### 【1.3】代码质量（40%）—— 推荐送审 Committer 代表作清单

按「特性代码（安全、可读、可维护）+ 资料代码（完整、易获取、正确、易理解）」双向组织 6 组核心代表作：

1. **编译器核心架构代表作 — [`!49886`](https://gitcode.com/Ascend/pytorch/pull/49886)（`+995 / -317`，master）**
   - **标题**：`fix(inductor): 按profiler劣化不超过10%筛选Triton-EX lowering黑名单`
   - **亮点**：彻底扭转 Triton-EX 对上游 lowering“默认白名单阻断”的保守策略，改为数据驱动的显式黑名单 `LOWERING_FALLBACK_NAMES`；基于 1,040 份 `torch_npu.profiler` CSV 数据以 `compiled/eager ≤ 1.10` 为客观门限，清晰拆分为常规黑名单（579 算子）与精度守护名单（93 算子），消除隐式放行风险，大幅提升可维护性与后续算子演进透明度。
2. **C++/Python 核心运行时性能优化 — [`!41734`](https://gitcode.com/Ascend/pytorch/pull/41734)（`+340 / -2`，同步 6 分支 `!41836`~`!41840`）**
   - **标题**：`feat(inductor): dispatcher-free _empty_strided_npu fast-path allocation`（关联 [`#2888`](https://gitcode.com/Ascend/pytorch/issues/2888)）
   - **亮点**：在 `InitNpuBindings.cpp` 与 `TensorFactories.{h,cpp}` 实现绕过 PyTorch Dispatcher 的 `_empty_strided_npu` 快速分配路径，直接削减 Inductor 高频中间张量分配的主机分发开销（~2us/次）；接口参数校验完备、支持非连续 stride/多 dtype/多卡与空张量边界，并零回归同步至 `v2.7.1`~`v2.12.0` 全线维护分支。
3. **Inductor 图编译训练正确性闭环 — [`!47685`](https://gitcode.com/Ascend/pytorch/pull/47685)（`+394 / -3`，master）**
   - **标题**：`[fix] support graphsafe RNG state replay in NPU Inductor`（关联 RFC [`#5427`](https://gitcode.com/Ascend/pytorch/issues/5427)）
   - **亮点**：打通 `torch.compile` + AOTAutograd + `activation_checkpoint(preserve_rng_state=True)` + `dropout` 的 NPU 可重放 RNG 状态链路，涵盖 `_npu_meta_registration.py`、`_dynamo.py`、`_inductor.py` 三层洁净解耦，无侵入破坏上游抽象。
4. **高阶算子与多进程工程健壮性 — [`!44287`](https://gitcode.com/Ascend/pytorch/pull/44287) + [`!44496`](https://gitcode.com/Ascend/pytorch/pull/44496) + [`!46317`](https://gitcode.com/Ascend/pytorch/pull/46317) / [`!47408`](https://gitcode.com/Ascend/pytorch/pull/47408)**
   - **亮点**：完整交付 FlexAttention 的 NPU AMP autocast 注册与 HOP 集成（`#3824`）；通过 `PatchManager` 统一设备校验逻辑（`!44496`）；使用惰性导入钩子彻底根治引入 patch 后多进程 spawn/fork 退出报 `EE1017` 的隐蔽缺陷（`#4797`）。
5. **安全合规与多版本应急交付 — [`!46978`](https://gitcode.com/Ascend/pytorch/pull/46978)（一次同步 13 个发布分支：`master` + `v2.7.1`~`v2.14.0` + `26.2.0` 商发线）**
   - **标题**：`fix(benchmark): restrict remote model code execution`（关联 [`#5082`](https://gitcode.com/Ascend/pytorch/issues/5082)）
   - **亮点**：定位并消除 `benchmarks/llm` 默认硬编码 `trust_remote_code=True` 的供应链安全隐患，重构为显式 `--trust-remote-code` 授权开关 + 40 位 commit SHA `--revision` 锁定，同步更新 Baichuan2/GLM4 README 安全使用指南。
6. **资料代码代表作（双仓覆盖）**
   - `Ascend/pytorch` [`!48251`](https://gitcode.com/Ascend/pytorch/pull/48251)（`+37` 文档行，同步社区 107 模型清单与说明）、[`!48438`](https://gitcode.com/Ascend/pytorch/pull/48438)（`+51` 文档行，补充 TorchBench 新增模型依赖与数据准备指南）、[`!46978`](https://gitcode.com/Ascend/pytorch/pull/46978)（LLM 安全配置 README）。
   - `Ascend/op-plugin` [`!5529`](https://gitcode.com/Ascend/op-plugin/pull/5529) & [`!5528`](https://gitcode.com/Ascend/op-plugin/pull/5528)（关联 [`#308`](https://gitcode.com/Ascend/op-plugin/issues/308)，修复自定义 API 接口文档中的语义不一致、数学公式错误与参数类型错误，待合入）。

### 【1.4】代码重构（20%）—— 模块级重构申报

建议明确申报 **2 项模块级重构**（每项 +2 分，另附 1 项辅助佐证）：

1. **模块级重构一：Triton-EX Lowering 注册机制由白名单重构为数据驱动显式黑名单（[`!49886`](https://gitcode.com/Ascend/pytorch/pull/49886)，`+995/-317`）**
   - **重构范围**：`torch_npu/_inductor/triton_experimental/` 模块（`lowering.py` + `lowering_fallback_list.py` + 10 个测试文件）。
   - **重构收益**：消除“每接入一个 PyTorch 上游算子都需手工加白名单”的扩展瓶颈，以统一黑名单策略 + 量化 profiler 准入机制替代 `GENERATE_LIST/KEEP_UPSTREAM_LIST` 碎片化维护，直接释放大批上游 lowering 进入 Triton-EX 编译路径。
2. **模块级重构二：PTA TorchBench 评测框架系统性重构与上游 GPU 社区对齐（10 个 master 合入 PR 系列）**
   - **涉及 PR**：[`!45981`](https://gitcode.com/Ascend/pytorch/pull/45981) & [`!46360`](https://gitcode.com/Ascend/pytorch/pull/46360)（元数据前后向兼容）、[`!48251`](https://gitcode.com/Ascend/pytorch/pull/48251)（社区 107 模型清单对齐）、[`!48263`](https://gitcode.com/Ascend/pytorch/pull/48263)（dict 输入训练支持）、[`!48438`](https://gitcode.com/Ascend/pytorch/pull/48438)（依赖与数据路径重构）、[`!48634`](https://gitcode.com/Ascend/pytorch/pull/48634)（HF 路由与编译耗时统计修复）、[`!49037`](https://gitcode.com/Ascend/pytorch/pull/49037)（关闭 HF KV Cache 对齐上游）、[`!50440`](https://gitcode.com/Ascend/pytorch/pull/50440)（`--model-list` 修复）、[`!50517`](https://gitcode.com/Ascend/pytorch/pull/50517)（NPU HF32 对齐 CUDA TF32）、[`!50852`](https://gitcode.com/Ascend/pytorch/pull/50852)（transformers 4.57 SDPA 兼容）、[`!51422`](https://gitcode.com/Ascend/pytorch/pull/51422)（对齐上游 Adam 优化器并收窄 eager 豁免范围，同步 3 个 `26.3.0` 分支 `!51437`~`!51439`）。
   - **重构收益**：根治历史老版本 runner 与上游 PyTorch benchmark 脱节导致的大量精度误报与指标失真，使 NPU 与 GPU 在同一基准口径下可比、可看护。
3. **辅助重构佐证**：[`!41734`](https://gitcode.com/Ascend/pytorch/pull/41734)（Inductor 张量分配快路径重构）与 [`!44496`](https://gitcode.com/Ascend/pytorch/pull/44496)/[`!46317`](https://gitcode.com/Ascend/pytorch/pull/46317)（FlexAttention PatchManager + 惰性加载解耦重构）。

---

## 二、开发者测试（10 分）

### 【2.1】测试设计（40%）与 【2.3】DT 代码质量（40%）

全年 master 主线新增 DT **669 行**（全分支合计 **1,814 行**），形成 **4 组代表性测试设计 + 1 篇开源测试矩阵 RFC**：

| 代表 PR | 新增/重构 DT 文件 | DT 行数 | 用例结构与测试设计亮点（送审 Committer 卖点） |
|---|---|---:|---|
| [`!49886`](https://gitcode.com/Ascend/pytorch/pull/49886) | `test/_inductor/triton_experimental/test_lowering_fallback_blacklist.py`（+ 同步升级 9 个存量回归文件） | +206 | **表驱动契约测试（10 个测试函数 / 41 组子用例）**：系统覆盖白转黑策略 (`test_policy`)、注册一致性 (`test_registration`)、精度守护名单 (`test_precision_guard`)、`logical_and` codegen 与融合 (`test_logical_and_codegen_and_fusion`)、原生精度 (`test_native_precision`) 与原地修改/别名安全 (`test_mutation_and_alias`)，可扩展性极强。 |
| [`!41734`](https://gitcode.com/Ascend/pytorch/pull/41734) | `test/npu/test_empty_strided_npu.py`（同步 6 分支） | +222 | **C++ 运行时接口全维度边界设计（9 个测试函数）**：覆盖空张量、全 dtype 矩阵、非连续 stride/storage_offset、大尺寸分配、多卡 device 指定、pinned/非法参数异常处理等边界契约，确保绕过 Dispatcher 后零语义退化。 |
| [`!47685`](https://gitcode.com/Ascend/pytorch/pull/47685) | `test/_inductor/triton_experimental/test_graphsafe_rng_replay.py` | +167 | **分层+端到端编译训练确定性测试（4 个测试函数）**：由底向上依次验证 Philox seed/offset NPU 感知、graphsafe state 保存/恢复、functionalized seed/offset 在 TE 中重放、以及 `checkpoint + dropout(preserve_rng_state=True)` 端到端一致性。 |
| [`!44287`](https://gitcode.com/Ascend/pytorch/pull/44287) / [`!44496`](https://gitcode.com/Ascend/pytorch/pull/44496) | `test/nn/test_npu_flexattention.py` 等 | +74 / +35 | 覆盖 FlexAttention eager + inductor 双路径及 NPU AMP autocast 混合精度、PatchManager 非法设备拦截校验。 |
| 开源测试前移 | [`#5457`](https://gitcode.com/Ascend/pytorch/issues/5457) `[RFC] triton_experimental checkpoint/AMP 训练正确性回归矩阵` | — | 在编码前将 checkpoint/AMP/RNG/deterministic 回归矩阵开源化、结构化，直接契合「测试前移」导向。 |

### 【2.2】所交付代码相关的问题单数量（20%）—— 满分举证

- **QA 测试提单数**：**0 个**（本人确认）。
- **代码缺陷密度**：
  - 按最严格 master 去重口径：`0 / 2.863 KLOC = 0.00 个/KLOC`；
  - 按全分支合入口径：`0 / 5.939 KLOC = 0.00 个/KLOC`；
- **对应评分档位**：`< 2 个/KLOC` → **100% 满分（2.0 / 2.0 分）**。

---

## 三、软件设计（10 分）

### 【3.1】软件设计（100%）—— 开源设计交付件举证

1. **GitCode 社区公开发表的 4 篇开源 `[RFC]` 设计交付件（直接匹配评价标准）**：
   - **RFC 1（已闭环落地）**：[`Ascend/pytorch#5427`](https://gitcode.com/Ascend/pytorch/issues/5427) — `[RFC] NPU 编译训练支持可重放 RNG state`
     - 设计落地：已通过 [`!47685`](https://gitcode.com/Ascend/pytorch/pull/47685) 合入 `master`，并配套 852 行深度设计解读交付件 [pr_47685_replayable_rng_explained.md](file:///D:/code/BenchBoard/docs/pr_47685_replayable_rng_explained.md)。
   - **RFC 2**：[`Ascend/pytorch#5455`](https://gitcode.com/Ascend/pytorch/issues/5455) — `[RFC] triton_experimental 支持 deterministic reduction`
   - **RFC 3**：[`Ascend/pytorch#5456`](https://gitcode.com/Ascend/pytorch/issues/5456) — `[RFC] triton_experimental 对齐 saved tensor 与 backward`
   - **RFC 4**：[`Ascend/pytorch#5457`](https://gitcode.com/Ascend/pytorch/issues/5457) — `[RFC] triton_experimental checkpoint/AMP 训练正确性回归矩阵`
2. **配套社区需求/根因设计 Issue（全年公开提报 31 个 Issue）**：
   - 典型代表：[`#2888`](https://gitcode.com/Ascend/pytorch/issues/2888)（`_empty_strided_npu` 快路径设计）、[`#3824`](https://gitcode.com/Ascend/pytorch/issues/3824)（FlexAttention AMP/HOP 集成设计）、[`#5568`](https://gitcode.com/Ascend/pytorch/issues/5568)（PTA 与社区 Benchmark 稳定集对齐方案）、[`#5920`](https://gitcode.com/Ascend/pytorch/issues/5920)（Ascend950 static Triton launcher 跨 tile 写冲突架构分析）、[`#6724`](https://gitcode.com/Ascend/pytorch/issues/6724)（AOTI 常量缓冲跨流时序设计）、[`#6762`](https://gitcode.com/Ascend/pytorch/issues/6762)（上游 Adam 对齐与 CANN `EmbeddingDenseGradV2` 根因定界）。
3. **沉淀体系化技术设计/架构文档（[BenchBoard/docs](file:///D:/code/BenchBoard/docs/) 共 28 篇，超 7,000 行）**：
   - [pr_47685_replayable_rng_explained.md](file:///D:/code/BenchBoard/docs/pr_47685_replayable_rng_explained.md)（852 行）
   - [pytorch_ascend_pta_benchmark_guard_analysis_20261008.md](file:///D:/code/BenchBoard/docs/pytorch_ascend_pta_benchmark_guard_analysis_20261008.md)（632 行）
   - [benchmark_fusion_gap_analysis.md](file:///D:/code/BenchBoard/docs/benchmark_fusion_gap_analysis.md)（498 行）
   - [pytorch_community_three_suite_yaml_analysis_20261008.md](file:///D:/code/BenchBoard/docs/pytorch_community_three_suite_yaml_analysis_20261008.md)（484 行）
   - [triton_experimental_vs_gpu_triton_learning_roadmap.md](file:///D:/code/BenchBoard/docs/triton_experimental_vs_gpu_triton_learning_roadmap.md)（392 行）
   - [eager_two_runs_differ_8models_analysis_20261209.md](file:///D:/code/BenchBoard/docs/eager_two_runs_differ_8models_analysis_20261209.md)（152 行）

---

## 四、代码检视（20 分）

### 【4.1】检视意见质量（50%）—— 强冲优秀（Top 20%）举证

GitCode 全年提取出 **11 条针对他人 PR 的行内深度技术检视（`DiffNote`）**，覆盖 **8 个他人 PR**，**0 条编码规范类低质量评论**，几乎全部具备「精准定位问题点 + 根因/复现构造 + 可落地修复方案 + 回归用例要求」四要素，涵盖**数值精度、异步并发竞态、内存语义安全、编译器 Cost Model、数据结构契约、CI 版本门控、假绿单测拦截与性能把关** 8 大高价值维度：

| # | 日期 | 被检视 PR | 检视维度 | 核心检视内容与实际落地成效 |
|---:|---|---|---|---|
| 1 | 2026-11-07 | [`!48375`](https://gitcode.com/Ascend/pytorch/pull/48375) | **数值精度/FP32 溢出** | **一针见血拦截真实数值溢出 Bug**：指出 Welford 归约合并使用 `sum(mean * weight)` 在 FP32 大数值输入下易溢出；作者按建议实测 `1e34` 成功复现 `inf` 溢出，随即重写为归一化权重 `sum(mean * (w/sum(w)))` 并新增 `test_large_magnitude_mean_does_not_overflow` 回归用例。 |
| 2 | 2026-10-23 | [`!47894`](https://gitcode.com/Ascend/pytorch/pull/47894) | **并发同步/数据竞争** | **拦截异步 D2H 竞态缺陷**：指出 NPU→CPU 且 `non_blocking=True` 时异步写入 pinned CPU buffer 后立即在 CPU 执行 `permute().contiguous()` 缺少等待 D2H 完成的同步，会读到未写完数据；给出两种修复方案（CPU 转布局前等同步 / 先在 NPU 转布局再拷回）并要求补充 4D/5D 回归用例。 |
| 3 | 2026-10-23 | [`!47894`](https://gitcode.com/Ascend/pytorch/pull/47894) | **内存语义/Aliasing** | **拦截 `copy=True` 违约返回共享 storage**：指出 `C=1` 或 `H=W=1` 单例维度下复用 `self` 会导致 `contiguous()` 不发生拷贝，直接给出复现用例 `x.shape=(2,1,3,4)` 修改 `y` 污染 `x`，并提醒同步核查 5D 场景。 |
| 4 | 2026-11-25 | [`!47894`](https://gitcode.com/Ascend/pytorch/pull/47894) | **性能权衡把关** | 持续跟踪上述修复引入的 D2H stream sync，提醒评估对 `non_blocking=True` 耗时的影响并补充典型 shape 性能对比数据。 |
| 5 | 2026-10-23 | [`!48294`](https://gitcode.com/Ascend/pytorch/pull/48294) | **编译器 Cost Model** | **跨 PR 联动架构级检视**：结合并行 PR `#47844` 指出 TE reject 分支已回落 `super().codegen_combo_kernel`（仍会发射 generic combo），此处却按单核之和估时导致 `ms_combo - ms_clone < ms_standalone` 恒不成立、误杀有收益的 generic fusion；建议 benchmark 与 codegen 统一分派并补充双 PR 叠加回归。 |
| 6 | 2026-10-23 | [`!47950`](https://gitcode.com/Ascend/pytorch/pull/47950) | **测试有效性/假绿拦截** | **精准识破空跑假绿 UT**：指出用例中三个 `sort` 均走 extern fallback 且未开启 `combo_kernels`，两个源码断言在完全不经过 TE 组合归约路径时也能通过；给出保留 smoke + 新增 `sum/mean` 下沉归约 + 显式开 combo 的改造方案。 |
| 7 | 2026-10-23 | [`!48211`](https://gitcode.com/Ascend/pytorch/pull/48211) | **CI 版本门控缺陷** | **拦截 CI 静默全跳过隐患**：指出 4 条用例均标 `max="2.13"` 而在 2.14/2.15/2.16 CI 中会被 `runIfVersion` 全部静默跳过，本地 pytest 却会假通过；同时举一反三交叉排查出 `#47950` 存在同类问题。 |
| 8 | 2026-10-23 | [`!48211`](https://gitcode.com/Ascend/pytorch/pull/48211) | **测试覆盖/开关遗漏** | 指出两条 `no_bench` 用例未关闭 `combo_kernels_autotune`（默认=1），导致本应保护的无调优分支完全未执行；对照上游 `carve_out`/`persistent_reduction` 用例给出显式设 `0` 的精准修改建议。 |
| 9 | 2026-11-25 | [`!49267`](https://gitcode.com/Ascend/pytorch/pull/49267) | **数据结构契约一致性** | 指出 TE combo kernel 签名共享 `XBLOCK`，但 `block_arg_names` 和 `default_config` 却写为 `XBLOCK_0/1`，存在下游消费不匹配风险，建议补齐实际消费 metadata 的测试。 |
| 10 | 2026-11-07 | [`!48805`](https://gitcode.com/Ascend/pytorch/pull/48805) | **算子数值边界与性能** | 把关 `log1p` 切 Triton 生成后的小数值与接近 `-1` 区间数值精度及典型场景 NPU 性能。 |
| 11 | 2026-11-05 | [`!48376`](https://gitcode.com/Ascend/pytorch/pull/48376) | **性能防劣化门禁** | 把关直接复用上游 lowering 分解时的性能回归验证。 |

> 以上全部 11 条评论原文（verbatim）及另外 18 条他人 PR 评审签核（`/lgtm` 等）完整收录在 Excel 工作表 `代码检视明细(4.1_4.2)` 中，可直接导出提交 Committer 评审。

### 【4.2】检视意见数量（50%）—— 真实数据盘点与补齐建议

- **GitCode（`liuyutong_bury`，`2026-06-05`~`2026-12-12`）去重总评论 = 199 条**：
  - 他人 PR 深度行内技术检视（`DiffNote`）：**11 条**（覆盖 8 个 PR）；
  - 他人 PR `/lgtm` 评审签核 & CI 协同：**18 条**（`16 /lgtm` + `2` 次触发）；
  - 自身 PR 技术讨论/验证回复：**20 条** + Issue 讨论：**8 条**；
  - 自身 PR CI 机器人触发指令（`compile`/`retry` 等，不计入有效检视）：**142 条**。
- **风险与建议**：
  - 参考阈值为 **200 条/年度**。当前 GitCode 仅覆盖 6 月至 12 月且有效检视数量偏少；
  - **建议 1**：核查 2026 年 1~6 月在 **Gitee 或其他蓝区账号** 是否有 PR 检视记录，若有请合并补录；
  - **建议 2**：在白盒截止窗口前，保持当前高质量标准，主动多承接 `Ascend/pytorch` 与 `Ascend/op-plugin` 的 PR Review，同步拉升 4.2 数量分。

---

## 五、软件文化（10 分）—— 本人自填占位

- **【5.1】参与 CMC/SubCMC 年度规划重点工作（50%）**：*（由本人补充：SubCMC 例会组织、商发分支评审、奖项、规范制定等举证）*
- **【5.2】软件氛围建设（50%）**：*（由本人补充：在开发部或 SIG 中的方案串讲、技术分享等，一次 50% 上限 100%）*

---

## 六、软件工程（5 分）

### 【6.1】蓝区工程能力提升（100%）—— 强烈建议申报

围绕 **Ascend PTA 社区级 Benchmark 自动化评测与看护体系（BenchBoard）** 实现蓝区工程易用性与效率大幅跃升：

1. **三后端全自动日构建与版本化对比看板**：
   - 打通 **107 推理 + 87 训练 × 3 后端（`dvm` / `triton` / `triton-experimental`）= 582 用例**的自动化评测流水、Web 看板对比与定时巡检，支持 `2.13` / `2.14` / `2.15` 与 `Ascend950` 多版本横向回溯（参见 [benchmark_pipeline_overview_20260923.md](file:///D:/code/BenchBoard/docs/benchmark_pipeline_overview_20260923.md)、[versioned_benchmark_pipeline.md](file:///D:/code/BenchBoard/docs/versioned_benchmark_pipeline.md)）。
2. **无损冷启动编译耗时采集与精/性能解耦工程方案**：
   - 攻克高精度 2-step 对齐上游门禁与 5-step E2E 性能统计解耦难题，实现三后端无损 `op_compile_time` 冷启动编译耗时自动化采集与 Excel 报告产出，为编译器冷启动优化提供可量化基线。
3. **离线环境 12 项数据集/缓存缺口闭环与团队复现资产沉淀**：
   - 补齐内网离线模型权重与数据集闭环，沉淀 **28 篇复现手册与看护 Wiki**（如 [benchmark_2.15_reproduction_guide.md](file:///D:/code/BenchBoard/docs/benchmark_2.15_reproduction_guide.md)、[community_dashboard_106_models_wiki.md](file:///D:/code/BenchBoard/docs/community_dashboard_106_models_wiki.md)），并将关键工程改进回馈社区主线（`!48251`、`!48438`、`!48634`、`!50440`、`!50517`、`!50852`、`!51422`），将原需人工数日的全量回归压缩为无人值守隔夜闭环。

---

## 七、AI 辅助效率提升（10 分）与附加项（5 分）

- **【7.1】AI 工具优秀实践分享（50%）**：*（由本人补充）*
- **【7.2】提升 AI 工具可用性（50%）**：*（由本人补充；如本机 [skills_overview.md](file:///D:/code/BenchBoard/docs/skills_overview.md) 中已沉淀的可复用 Skill/工作流材料可作为佐证）*
- **【8.1】参与外部开源（附加 5 分）**：2026 年度无外部上游开源社区 PR/RFC/Committer 任职（0 分）。
