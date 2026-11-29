# RethinkOPD 项目主页

主页入口为 `index.html`（与 `rethinkopd.html` 同步，可直接作为 GitHub Pages 根目录发布）。采用与 `worldbench/worldbench.github.io` 一致的纯静态结构，无 Node 构建或外部 CDN 依赖，直接通过本地静态服务器或浏览器即可使用全部交互图表、论文高清图放大镜与匹配案例滑块对比。

## 本地预览

```bash
cd html
python3 -m http.server 8000 --bind 127.0.0.1
# 打开 http://127.0.0.1:8000/rethinkopd.html
```

## 与最新 Overleaf 论文同步内容

本页面已按 Overleaf 最新版技术报告（项目 `6abba730c9f34738692a1679`，commit `afaed0c`）全面更新：

- **作者与机构**：全部 19 位作者与 10 所机构（NUS、PolyU、UC Berkeley、Duke、UW、HKUST、CMU、Independent Research、UNC-Chapel Hill、NTU）及对应官方 logo（含从 Overleaf 渲染的 PolyU / CMU / NTU / UNC 与更新版 UW 高清透明 logo）。
- **核心叙事与方法**：完整覆盖扩散 OPD 现象学分析（等时间/等数据预算翻转 17/52、单轨迹查询数解释 83.0% / 密集速度匹配 +10.9%、held-out 72.2%、TIM 深层解码块 CKA 对齐）、底层机制（冻结轨迹干预 `k=1` 锁定 80.2% 编辑方向、5.75× 求解步长放大与低噪声 10/13 路线领先、12/12 无跨路线正则单路线 RL held-out 遗忘与两条选师法则）、在线 Joint RL 与多奖励蒸馏边界，以及提出的 **PrefixOPD**（−44.5% 活跃训练时间、跳过 9/11 编辑前向、+15.5% 三路线编辑诊断套件、+23.6% 结构保持、+28.7% 最弱准则、+9.3% 全 8 路线编辑、+3.7% T2I、近半算力超越等数据 λ=2 外推，以及 GPT-5.5 vs. InternVL2.5-8B 跨评委一致性 r=0.928 / 85.9%）。
- **高清论文图表与交互组件**：内嵌最新版 Overleaf `fig_01`、`fig_02`、`fig_03`、`fig_04`、`fig_05`、`fig_06`、`fig_07`、`fig_08`、`fig_17`、`fig_18`（均支持点击放大），采用官方 arXiv / GitHub / Hugging Face 品牌图标与 5×2 均衡机构栏，并新增 **PrefixOPD 位移调度模拟器（实时拖动 `s` 观察 `|Δσₖ|` 变化与前向节省）**、**查询密度消融交互图（Fig. 8b）**、**12 对单路线 RL 遗忘交互谱（Fig. 6 / Table 4）**、**PrefixOPD 帕累托前沿交互散点 + 多指标条形图（Table 3）**、**跨评委相关性与 OLS 回归散点（Fig. 18）**，以及居中自适应比例的三标签 A/B 案例对比浏览器（Fig. 17 / Fig. 9 / Fig. 16）。

## 目录结构

- `rethinkopd.html`：项目主页入口（支持 EN / 中文 一键切换）
- `assets_common/`：通用样式、原生 SVG 图表库与机构官方 logo
- `assets/rethinkopd/`：页面样式（`style.css`、`figures.css`）、交互逻辑（`main.js`）、完整数值数据（`data.json` / `data.js`）、最新论文高清图（`figures/`）与匹配定性对比原图（`examples/`）
