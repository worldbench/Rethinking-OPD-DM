/* Awesome Diffusion On-Policy Distillation — Interactive Paradigm Atlas & Explorer Engine */
(function () {
  "use strict";

  const DATA = window.OPD_HUB_DATA;
  if (!DATA) return;
  const LOGO_BASE = window.OPD_HUB_LOGO_BASE || "assets/logos/";
  const ASSET_VER = window.OPD_HUB_ASSET_VER ? `?v=${encodeURIComponent(window.OPD_HUB_ASSET_VER)}` : "";
  const logoSrc = (rel) => `${LOGO_BASE}${esc(rel)}${ASSET_VER}`;

  const MODALITY_META = {
    image_flow: { en: "Image & Flow", zh: "图像扩散 / 流匹配", color: "#125c4b" },
    discrete_dlm: { en: "Discrete dLLM", zh: "离散扩散 LM", color: "#1a73e8" },
    video_mm: { en: "Video & Multimodal", zh: "视频 / 世界模型 / 多模态", color: "#b5473c" },
    robotics_3d_audio: { en: "3D · VLA · Audio", zh: "3D / 机器人 / 语音 / 科学", color: "#d18a30" },
  };

  const SUPPORT_META = {
    student_state: {
      en: "Student states",
      zh: "学生访问状态",
      desc_en: "Teacher velocities, transitions, token logits, or features queried directly at states visited by the current student.",
      desc_zh: "直接在当前学生采样访问到的状态上查询教师速度场、转移分布、词表 logits 或中间特征。",
      color: "#125c4b",
    },
    student_trajectory: {
      en: "Student trajectories",
      zh: "学生延续轨迹",
      desc_en: "Multi-step student continuations or flow-map jumps supervised against teacher paths branching from a student state.",
      desc_zh: "从同一学生状态出发，监督后续多步学生延续轨迹或流图跳跃与教师路径之间的一致性。",
      color: "#1a73e8",
    },
    sample_distribution: {
      en: "Endpoint distributions",
      zh: "终态样本分布匹配",
      desc_en: "Generated student endpoints re-noised or remasked and matched to teacher/data laws via score or divergence gradients.",
      desc_zh: "对学生生成终态重新加噪或重掩码，通过 score 差、Sinkhorn 或散度梯度匹配教师/数据分布。",
      color: "#d18a30",
    },
    mixed_recent: {
      en: "Mixed / EMA replay",
      zh: "混合支撑 / 近期回放",
      desc_en: "Replay mixtures, EMA behavior policies, or mixed teacher-student rollouts refreshed periodically rather than every step.",
      desc_zh: "使用回放缓冲、EMA 行为策略或师生混合轨迹定期刷新，介于离线与严格实时 on-policy 之间。",
      color: "#6e3fa9",
    },
  };

  const SECTION_COLORS = {
    "1_image_flow_opd": "#125c4b",
    "2_discrete_dlm": "#1a73e8",
    "3_video_mm_opd": "#b5473c",
    "4_3d_robotics_audio": "#c6761f",
  };

  const OBJ_ZH = {
    "Distribution Matching": "分布匹配 (DMD / Score)",
    "Feature Alignment": "中间特征对齐",
    "Forward KL / JSD": "前向 KL / JSD",
    "Prefix Truncation": "前缀截断 (Prefix)",
    "Privileged / Self-Teacher": "特权上下文 / 自教师",
    "Reverse KL": "逆向 KL (Reverse KL)",
    "Reward / Verifier": "奖励 / Verifier 信号",
    "State Supervision": "状态监督",
    "Target Extrapolation": "目标外推 (Extrapolation)",
    "Token Logits": "词表 Logits",
    "Transition Matching": "转移分布 / 流图匹配",
    "Velocity MSE": "速度场 MSE",
  };

  const MODALITY_ORDER = ["image_flow", "discrete_dlm", "video_mm", "robotics_3d_audio"];
  const SUPPORT_ORDER = ["student_state", "student_trajectory", "sample_distribution", "mixed_recent"];
  const ERA_ORDER = ["2026 Mar–May", "2026 Jun–Jul", "2026 Aug", "2026 Sep", "2026 Oct", "2026 Nov", "2026 Dec"];

  /* 4 Pure Diffusion OPD Swimlanes */
  const SWIMLANES = [
    { id: "image_flow", en: ["Image Diffusion", "& Flow OPD"], zh: ["图像扩散", "与流匹配 OPD"], color: "#125c4b", bg: "#f4faf7" },
    { id: "discrete_dlm", en: ["Discrete", "Diffusion LM"], zh: ["离散扩散", "语言模型 dLLM"], color: "#1a73e8", bg: "#f5f9ff" },
    { id: "video_mm", en: ["Video, World &", "Multimodal OPD"], zh: ["视频、世界模型", "与统一多模态"], color: "#b5473c", bg: "#fdf6f5" },
    { id: "robotics_3d_audio", en: ["3D, Robotics,", "Audio & Science"], zh: ["3D · 机器人 ·", "语音与科学"], color: "#c6761f", bg: "#fdf9f2" },
  ];

  /* 45 Curated Landmark Diffusion OPD Papers for the Default Backbone View */
  const LANDMARK_IDS = new Set([
    // Lane 1: Image Diffusion & Flow OPD (15)
    "flow_opd", "diffusion_opd", "d_opsd_image", "collection_lora", "dance_opd",
    "flow_cts", "pdm_cfg", "step_opd", "diffusion_opsd", "flowerase_opd",
    "phase_opd", "prefix_opd", "dexopd", "care_opd", "r_opsd",
    // Lane 2: Discrete DLM OPD (10)
    "opdlm", "self_future_d_opsd", "dopsd_text", "topd", "adaflash",
    "forkleft", "d_opd", "nld_uni", "rethinking_dlm_kd", "crossdlm",
    // Lane 3: Video & Multimodal OPD (10)
    "anyflow", "op_adv_flow_video", "opsd_v", "hpsd", "static_to_dynamic",
    "history_forcing", "omniopd", "physopsd", "anyflow2", "decode_video",
    // Lane 4: 3D, Robotics, Audio & Science OPD (10)
    "vla_opd", "trace_gs", "wam_opd_joint", "flow3d_opd", "fastopd",
    "vla_mopd", "hint_wam", "delayopsd", "robomopd", "reopd",
  ]);

  const state = {
    lang: "en",
    paradigmLens: "all",
    activeStage: "rollout",
    activeOptKey: null,
    lineageFocus: "core",
    showBridges: true,
    selectedPaperId: "prefix_opd",
    hoveredPaperId: null,
    track: "all",
    view: "cards",
    search: "",
    orgGroup: "all",
    modality: "all",
    support: "all",
    objective: "all",
    evidence: "all",
    era: "all",
    sort: "featured",
    codeOnly: false,
    showAllExplorer: false,
    timelineGroup: "modality",
    refTab: "surveys",
    expandedIds: new Set(),
    pb: { domain: "image_flow", teacher: "multi", budget: "time", reward: "no" },
  };

  /* =========================================================================
   * FIG 0: 6-STAGE INTERACTIVE DIFFUSION OPD PARADIGM BLUEPRINT
   * ========================================================================= */
  const PARADIGM_STAGES = [
    {
      id: "rollout",
      num: "①",
      pos: { x: 36, y: 22 },
      color: "#125c4b",
      tint: "#edf7f4",
      title_en: "Student Rollout & State Support",
      title_zh: "学生轨迹采样与状态支撑",
      formula: {
        all: "z_0 \\to z_1 \\to \\cdots \\to z_k \\;\\; (\\mathrm{sg})",
        image_flow: "\\tau \\le k_{\\max} \\;\\; (-81.8\\%\\;\\text{edit fwds})",
        video_rob: "x^{(1:m)} \\sim S_\\theta \\;\\; (\\text{KV cache / env})",
        dlm: "y_t \\sim S_\\theta(\\cdot \\mid y_{t+1}) \\;\\; (\\text{unmask})",
      },
      desc_en: "Determines who generates the training states, how far the student denoises/unmasks before stopping, and how fresh the rollout support remains relative to the current policy.",
      desc_zh: "决定由谁生成训练状态、学生展开到第几步停止，以及采样支撑分布相对当前学生策略的新鲜度。",
      opts: [
        {
          key: "prefix_trunc",
          lens: ["all", "image_flow", "video_rob"],
          pill_en: "Prefix Rollout Truncation",
          pill_zh: "前缀截断跳过无用后缀",
          gain_en: "Saves 81.8% edit steps",
          gain_zh: "省 81.8% 编辑前向",
          desc_en: "Stop the ODE rollout right after the last queried step $k_{\\max}$. With causal solvers and stop-grad targets, skipping suffix steps gives the exact same gradient while cutting training cost.",
          desc_zh: "在最后一个查询步 $k_{\\max}$ 后直接停掉 ODE 采样。只要是因果求解器并采用 stop-grad 目标，省掉后面多余步骤照样得到完全一样的梯度，大幅降算力。",
          papers: ["prefix_opd", "dance_opd", "flowmap_opd", "stepx_opd"],
        },
        {
          key: "causal_video_rollout",
          lens: ["all", "video_rob"],
          pill_en: "AR Video & Closed-Loop Rollouts",
          pill_zh: "自回归视频与闭环机器人采样",
          gain_en: "Fixes exposure bias",
          gain_zh: "消除展开暴露偏差",
          desc_en: "Train video, world-action, and VLA diffusion students on their own KV-cached frame histories and closed-loop robot rollouts instead of clean teacher frames.",
          desc_zh: "让视频与世界动作学生在自己生成的历史帧和闭环交互状态上展开训练，告别训练看真值、测试看自己输出的暴露偏差。",
          papers: ["opsd_v", "history_forcing", "decode_video", "compress_remember", "wam_opd_joint", "wam_opd_pwtr", "robomopd"],
        },
        {
          key: "traj_flowmap",
          lens: ["all", "image_flow", "video_rob", "dlm"],
          pill_en: "Flow-Map & Multi-Step Branching",
          pill_zh: "流图跳跃与多步延续监督",
          gain_en: "Any-step & multi-step",
          gain_zh: "多步延续与任意步",
          desc_en: "Compare multi-step student and teacher continuations starting from the same student state — FlowCTS, FlowMap-OPD, AnyFlow 2.0, StepBridge, TACD — or track consecutive unmasking steps in discrete diffusion.",
          desc_zh: "从同一个学生状态分叉，比对学生与教师后续多步延续或流图跳跃，代表方法包括 FlowCTS、FlowMap-OPD、AnyFlow 2.0、StepBridge 与 TACD，离散扩散里也有 OPTD 与 Rethinking DLM KD。",
          papers: ["flow_cts", "flowmap_opd", "anyflow", "anyflow2", "stepbridge", "tacd", "optd"],
        },
      ],
    },
    {
      id: "query",
      num: "②",
      pos: { x: 436, y: 22 },
      color: "#1a73e8",
      tint: "#eef4fe",
      title_en: "Query Allocation & Timing",
      title_zh: "查询时刻、位置与密度分配",
      formula: {
        all: "\\mathcal{I}_r \\subset \\{1,\\dots,N\\},\\;\\; K = |\\mathcal{I}_r|",
        image_flow: "\\text{T2I: } \\mathrm{Beta}(5,2)\\;(5.75\\times\\Delta\\sigma) \\;\\cdot\\; \\text{Edit: } k{=}1",
        video_rob: "t_q = \\phi(\\Delta t_{\\mathrm{step}}) \\;\\; (\\text{block / step})",
        dlm: "\\mathcal{M}_{\\mathrm{sel}} = \\mathrm{TopK}\\big(H(p_T)\\big)",
      },
      desc_en: "Controls where along the denoising or unmasking trajectory (high-noise vs. low-noise, token position, or temporal chunk) and how densely the teacher is queried.",
      desc_zh: "决定在去噪或解码轨迹的哪一时刻、哪些掩码位置查询教师，以及每条轨迹分配几次教师查询。",
      opts: [
        {
          key: "asym_timing",
          lens: ["all", "image_flow"],
          pill_en: "Task-Asymmetric & Staggered Timing",
          pill_zh: "任务非对称与分阶段时机",
          gain_en: "15.5% better editing",
          gain_zh: "编辑提升 15.5%",
          desc_en: "Generation and editing work in opposite ways: editing locks 80.2% of its direction at step 1, while text-to-image benefits from late shifted steps that are 5.75 times wider. PhaseOPD, FocusOPD, and TIDE also schedule early structure and late detail separately.",
          desc_zh: "生成与编辑的规律正好相反：编辑在第 1 步就锁定 80.2% 的方向，而文生图在位移调度下晚期步长扩大到 5.75 倍，监督放大最明显；PhaseOPD、FocusOPD 和 TIDE 同样按去噪阶段分时路由。",
          papers: ["prefix_opd", "phase_opd", "focus_opd", "tide"],
        },
        {
          key: "query_density",
          lens: ["all", "image_flow", "video_rob"],
          pill_en: "Sparse vs. Dense & Step-Tied Query",
          pill_zh: "稀疏与密集查询密度控制",
          gain_en: "83% equal-data lead",
          gain_zh: "解释 83% 等数据优势",
          desc_en: "How many times you query each trajectory flips which method wins: single-query DanceOPD leads in 3 of 4 equal-time runs, dense DiffusionOPD leads in 3 of 4 equal-data runs, while StepX-OPD and TACD tie query points directly to step size.",
          desc_zh: "每条轨迹查几次直接决定谁排第一：单点查询的 DanceOPD 在等算力下 4 赢 3，密集查询的 DiffusionOPD 在等数据下 4 赢 3，StepX-OPD 与 TACD 则把查询点直接和学生步长挂钩。",
          papers: ["dance_opd", "diffusion_opd", "flow_opd", "stepx_opd", "tacd"],
        },
        {
          key: "token_select",
          lens: ["all", "dlm"],
          pill_en: "Hesitation & Future-Block Selection",
          pill_zh: "犹豫度与未来块关键位筛选",
          gain_en: "Focused dLLM credit",
          gain_zh: "精准离散信用分配",
          desc_en: "Focus supervision on high-hesitation, surviving-trace, or future-dependent masked tokens — as in HOPD, TOPD, d-OPD, JustOPD, ForkLeft, and CT-OPD — rather than averaging every masked slot equally.",
          desc_zh: "挑出犹豫度高、最终留存或依赖未来块的关键掩码位重点监督，代表有 HOPD、TOPD、d-OPD、JustOPD、ForkLeft 与 CT-OPD，比所有位置平均分摊有效得多。",
          papers: ["hopd", "topd", "d_opd", "justopd", "forkleft", "ct_opd"],
        },
      ],
    },
    {
      id: "teacher",
      num: "③",
      pos: { x: 836, y: 22 },
      color: "#6e3fa9",
      tint: "#f5effc",
      title_en: "Teacher Interface & Source",
      title_zh: "教师接口、多专家路由与自教师",
      formula: {
        all: "T_r(z_k, c_{\\mathrm{priv}}) \\;\\;\\text{or}\\;\\; \\text{Self-Teacher}",
        image_flow: "r \\mapsto T_r(z_k) \\;\\; (\\text{50 LoRAs / MoE})",
        video_rob: "T(z_k, c_{\\mathrm{priv}}) \\;\\;\\text{or}\\;\\; a_{\\mathrm{bb}}",
        dlm: "p_{\\mathrm{AR}}(y_i \\mid y_{<i}) \\;\\;\\text{or}\\;\\; p_\\theta(y_i \\mid y_{t-\\delta})",
      },
      desc_en: "Defines who provides corrective supervision at the student state: hard-routed multi-experts, privileged-context self-teachers, cross-paradigm AR/image teachers, or black-box/reward-constructed targets.",
      desc_zh: "定义在学生状态上由谁提供监督：路由多专家、特权上下文自教师、跨范式/黑盒教师，或无外师的奖励构造目标。",
      opts: [
        {
          key: "multi_teacher",
          lens: ["all", "image_flow", "video_rob"],
          pill_en: "Multi-Teacher & Capability Fields",
          pill_zh: "多专家路由与连续能力场",
          gain_en: "Up to 50 LoRAs in one",
          gain_zh: "最多 50 专家合一",
          desc_en: "Merge 13 to 50 frozen specialists into a single student across image editing — PrefixOPD, DanceOPD, CollectionLoRA, CapField-OPD, Lens-MoRE — plus 3D, robotics VLA, multimodal, and audio generation.",
          desc_zh: "把 13 到 50 个冻结专家融进同一个学生，覆盖图像编辑、3D 几何 Flow3D-OPD、机器人 VLA-MOPD 与 RoboMOPD、多模态 IRIS-OPD 及音频 AudioMixdown。",
          papers: ["prefix_opd", "dance_opd", "diffusion_opd", "collection_lora", "capfield_opd", "lens_more", "flow3d_opd", "vla_mopd", "robomopd", "iris_opd", "audiomixdown"],
        },
        {
          key: "priv_self",
          lens: ["all", "image_flow", "video_rob", "dlm"],
          pill_en: "Privileged-Context Self-Teachers",
          pill_zh: "特权上下文与未来状态自教师",
          gain_en: "No external teacher",
          gain_zh: "无需外部教师",
          desc_en: "Feed extra training-only context to a same-model self-teacher — target features in D-OPSD, rewritten prompts in PE-OPSD and D-OPCD, physics code in PhysOPSD, future video in HINT-WAM, sync frames in DelayOPSD, radar in DistillCast, or later steps in d-OPSD and TSD.",
          desc_zh: "把训练期才有的额外信息喂给同一个自教师，比如目标特征、改写提示、物理代码、未来视频回顾、同步帧、未来雷达或更晚解码步，把这些优势直接内化进学生权重。",
          papers: ["d_opsd_image", "pe_opsd", "d_opcd", "mt_opsd", "physopsd", "lift_video", "hint_wam", "delayopsd", "distillcast", "self_future_d_opsd", "tsd"],
        },
        {
          key: "cross_blackbox",
          lens: ["all", "image_flow", "video_rob", "dlm"],
          pill_en: "Cross-Paradigm, Black-Box & Reward",
          pill_zh: "跨范式、黑盒动作与奖励目标",
          gain_en: "Breaks white-box lock",
          gain_zh: "打破同构白盒限制",
          desc_en: "Distill across model families or without white-box teachers: AR to dLLM in OPDLM, CrossDLM, and NLD-Uni; image to video in Static-to-Dynamic; black-box robot actions in PAD; and reward-built targets in DiffusionOPSD, R-OPSD, and Self-OPD.",
          desc_zh: "不再要求师生结构一致：涵盖 AR 转 dLLM、图编辑迁移到视频、黑盒物理动作蒸馏 PAD，以及无需外师的奖励自构造目标 DiffusionOPSD、R-OPSD 和 Self-OPD。",
          papers: ["opdlm", "crossdlm", "nld_uni", "static_to_dynamic", "pad_vla", "diffusion_opsd", "r_opsd", "self_opd"],
        },
      ],
    },
    {
      id: "target",
      num: "④",
      pos: { x: 836, y: 244 },
      color: "#c6761f",
      tint: "#fdf5eb",
      title_en: "Target Construction & Bridging",
      title_zh: "目标构造、外推与跨空间桥接",
      formula: {
        all: "\\tilde{u}_k = u_k + \\alpha(u_k - b_k) \\;\\;/\\;\\; \\mathrm{Bridge}(z_k)",
        image_flow: "\\tilde{u}_k = u_k + \\alpha(u_k - b_k), \\;\\; \\alpha = 0.25",
        video_rob: "u_{\\mathrm{clean}}(z_k) - u_{\\mathrm{drift}}(z_k)",
        dlm: "\\tilde{p}_T(y_i \\mid y_{\\setminus i}) \\;\\; (\\text{bidir. score})",
      },
      desc_en: "Transforms raw teacher outputs into extrapolated targets that surpass imitation, safe anchor-erased targets, or cross-architecture/representation bridges.",
      desc_zh: "对原始教师输出做外推增强、概念擦除锚定、CFG 解耦或异构潜空间/表征桥接，使学生突破纯模仿上限。",
      opts: [
        {
          key: "extrap",
          lens: ["all", "image_flow"],
          pill_en: "Reference & Dual Extrapolation",
          pill_zh: "单双参考目标外推与校准",
          gain_en: "Surpasses teacher",
          gain_zh: "安全超越教师上限",
          desc_en: "Push teacher velocity beyond student initialization $S_0$ in PrefixOPD, base or degraded references in STEP-OPD and DreOPD, dual references in DexOPD, calibrated rewards in CARE-OPD, or contrastive twins in Hindsight Twins.",
          desc_zh: "以学生初始模型 $S_0$、降质参考、双参考或奖励校准为锚点把教师纠偏方向温和放大，包括 PrefixOPD、STEP-OPD、DreOPD、DexOPD、CARE-OPD 与 Hindsight Twins，帮助学生超越纯模仿上限。",
          papers: ["prefix_opd", "step_opd", "dre_opd", "dexopd", "care_opd", "hindsight_twins"],
        },
        {
          key: "cfg_erasure",
          lens: ["all", "image_flow"],
          pill_en: "CFG Folding & Concept Erasure",
          pill_zh: "CFG 解耦折叠与安全概念擦除",
          gain_en: "Safe & clean guidance",
          gain_zh: "安全擦除不伤画质",
          desc_en: "Separate positive and CFG directions in PDM, fold guidance across scales in GFD-OPD, and build anchored erasure targets on student rollouts in FlowErase-OPD, OPSD-Erase, and AC-OPD.",
          desc_zh: "PDM 分离正分支与 CFG 方向消除负分支错配，GFD-OPD 跨尺度折叠 CFG，FlowErase-OPD、OPSD-Erase 与 AC-OPD 则在学生轨迹上做锚定概念擦除，减少对正常画面的副作用。",
          papers: ["pdm_cfg", "gfd_opd", "flowerase_opd", "opsd_erase", "ac_opd"],
        },
        {
          key: "space_bridge",
          lens: ["all", "image_flow", "video_rob"],
          pill_en: "Cross-VAE, Feature & Drift Bridges",
          pill_zh: "跨潜空间、表征与漂移解耦桥接",
          gain_en: "Heterogeneous & clean",
          gain_zh: "异构迁移与解耦漂移",
          desc_en: "Bridge mismatched teacher and student VAEs through pixels and DINOv2 features in Poly-OPD, Any-OPD, and FocusOPD, separate new video content from drift in DECODE, or align joint audio-video states in OmniOPD.",
          desc_zh: "Poly-OPD、Any-OPD 与 FocusOPD 用像素重加噪和 DINOv2 表征打通异构潜空间，DECODE 在长视频里把新内容变化和漂移拆开，OmniOPD 对齐音视频联合状态。",
          papers: ["poly_opd", "any_opd", "focus_opd", "decode_video", "omniopd", "multilive"],
        },
      ],
    },
    {
      id: "objective",
      num: "⑤",
      pos: { x: 436, y: 244 },
      color: "#b5473c",
      tint: "#fceeed",
      title_en: "Objective, Divergence & RL Coupling",
      title_zh: "损失函数、散度与 RL 联合优化",
      formula: {
        all: "\\mathcal{L}(\\theta) = \\mathbb{E}\\big[\\mathcal{D}(S_\\theta(z_k) \\,\\|\\, \\tilde{u}_k)\\big] + \\lambda\\mathcal{R}",
        image_flow: "\\|v_\\theta(z_k) - \\tilde{u}_k\\|_2^2 + \\lambda\\mathcal{R}_{\\mathrm{anchor}}",
        video_rob: "\\mathcal{L}_{\\mathrm{vel}} \\;/\\; \\mathcal{E}_{\\mathrm{score}} + \\gamma\\mathcal{L}_{\\mathrm{RL}}",
        dlm: "D_{\\mathrm{KL}}(p_\\theta \\,\\|\\, p_T) \\;/\\; \\mathrm{JSD}_\\beta + \\lambda\\mathcal{R}_{\\mathrm{TR}}",
      },
      desc_en: "Selects the divergence, process-level loss, and joint RL or trust-region regularization governing convergence stability and teacher-surpassing performance.",
      desc_zh: "选择决定收敛稳定性与超越教师能力的过程级损失、散度形式以及与强化学习联合优化的方式。",
      opts: [
        {
          key: "vel_trans",
          lens: ["all", "image_flow", "video_rob"],
          pill_en: "Velocity MSE & Analytic Trans-KL",
          pill_zh: "速度场 MSE 与解析转移 KL",
          gain_en: "Low-variance process",
          gain_zh: "低方差过程监督",
          desc_en: "Match continuous velocity fields in DanceOPD, PrefixOPD, Flow-OPD, and Outcome or Process, or match analytic Gaussian transitions in DiffusionOPD and VLA-MOPD for low-variance dense supervision.",
          desc_zh: "直接回归速度场 MSE 或解析高斯转移 KL，比标量奖励梯度方差小得多，也明显优于只模仿最终动作结果。",
          papers: ["prefix_opd", "dance_opd", "diffusion_opd", "flow_opd", "vla_mopd", "outcome_or_process"],
        },
        {
          key: "div_kl",
          lens: ["all", "dlm", "video_rob"],
          pill_en: "Reverse KL, JSD & Energy Score",
          pill_zh: "逆向 KL、广义 JSD 与能量分数",
          gain_en: "Mode-faithful transfer",
          gain_zh: "多模态稳健迁移",
          desc_en: "Combine reverse KL or generalized JSD with confidence weighting and trust-region anchors in dLLMs — TOPD, dOPSD, TSD, AdaFlash, MDraft, Rethinking DLM KD — or use energy scores in HINT-WAM and sequence reverse KL in DriftOPD.",
          desc_zh: "在离散 dLLM 里用置信度加权和信赖域锚定配合逆向 KL 或广义 JSD，包括 TOPD、dOPSD、TSD、AdaFlash 与 Rethinking DLM KD；机器人连续动作里则用 HINT-WAM 能量分数或 DriftOPD 序列逆向 KL。",
          papers: ["topd", "dopsd_text", "tsd", "adaflash", "mdraft", "rethinking_dlm_kd", "hint_wam", "driftopd"],
        },
        {
          key: "rl_coupled",
          lens: ["all", "video_rob", "dlm", "image_flow"],
          pill_en: "Combining OPD with Online RL",
          pill_zh: "OPD 与在线 RL 联合突破上限",
          gain_en: "Leaps past teacher",
          gain_zh: "突破教师能力上限",
          desc_en: "Pair dense OPD supervision with online verifier or environment RL so students beat their teachers: ReOPD, Two-Stage Embodied, VLA-OPD, Outcome-Routed DLM, FA-OPD, and iterative TIDE.",
          desc_zh: "把稠密的 OPD 教师监督和在线 RL 或验证器结合起来，让学生超过老师，包括 ReOPD、Two-Stage Embodied、VLA-OPD、Outcome-Routed DLM 与迭代 TIDE。",
          papers: ["reopd", "twostage_embodied", "vla_opd", "outcome_routed_dlm", "tide", "fa_opd"],
        },
      ],
    },
    {
      id: "guardrail",
      num: "⑥",
      pos: { x: 36, y: 244 },
      color: "#0f766e",
      tint: "#ecf8f7",
      title_en: "Screening, Budget Laws & Anti-Hacking",
      title_zh: "教师体检、预算规律与反劫持护栏",
      formula: {
        all: "\\theta \\leftarrow \\theta - \\eta\\nabla_\\theta\\mathcal{L} \\;\\cdot\\; \\text{Rules 1\\&2}",
        image_flow: "\\Delta_{\\mathrm{target}} > 0 \\;\\land\\; \\Delta_{\\mathrm{held\\text{-}out}} \\ge 0",
        video_rob: "\\epsilon_{\\mathrm{drift}} \\perp \\epsilon_{\\mathrm{content}} \\;\\; (\\text{anti-drift})",
        dlm: "D_{\\mathrm{KL}}(p_\\theta \\,\\|\\, p_{\\mathrm{ref}}) \\le \\delta_{\\mathrm{TR}}",
      },
      desc_en: "System-level governance closing the loop: auditing teachers before distillation, reporting dual budgets fairly, and preventing reward hacking, catastrophic forgetting, and long-horizon drift.",
      desc_zh: "闭环的系统级护栏：蒸馏前筛选教师、在双预算下公平评估，并防患奖励劫持、跨路线遗忘与长程漂移。",
      opts: [
        {
          key: "rules_1_2",
          lens: ["all", "image_flow", "video_rob"],
          pill_en: "Teacher Validation Rules 1 & 2",
          pill_zh: "蒸馏前双项教师体检",
          gain_en: "Prevents 42.5% drop",
          gain_zh: "规避 42.5% 掉分",
          desc_en: "Unregularized single-route RL teachers hurt held-out editing in all 12 pairs by up to 42.5%. Check every candidate teacher for both target gain and non-target retention before distilling, or preserve geometry with GeoMerge-OPD and Dual-Teacher MI-OPD.",
          desc_zh: "缺少跨路线正则的单任务 RL 教师在全部 12 组对比里都伤了未见编辑能力，最多掉分 42.5%。蒸馏前要先检查目标提升和跨路线保留，或用 GeoMerge-OPD、Dual-Teacher MI-OPD 守住原有能力。",
          papers: ["prefix_opd", "diffusion_opd", "geomerge_opd", "dual_teacher_mi"],
        },
        {
          key: "budget_protocol",
          lens: ["all", "image_flow", "dlm"],
          pill_en: "Dual-Budget Protocol & Calibration",
          pill_zh: "双预算对比与置信度校准",
          gain_en: "32.7% rank flips",
          gain_zh: "32.7% 路线翻盘",
          desc_en: "Always report both equal GPU-time and equal data because rankings flip on 17 of 52 routes. Pair this with unbiased confidence calibration in Un-OPD and COPSD or weak-teacher repulsion in SMD.",
          desc_zh: "对比方法时要同时报等算力和等数据，因为 52 条路线里有 17 条会翻盘；离散扩散和少步 OPD 还可以配合 Un-OPD、COPSD 校准和 SMD 弱教师排斥来稳住收敛。",
          papers: ["prefix_opd", "dance_opd", "un_opd", "copsd", "smd"],
        },
        {
          key: "anti_hack_drift",
          lens: ["all", "image_flow", "video_rob"],
          pill_en: "Anti-Hacking & Anti-Drift Guards",
          pill_zh: "反奖励劫持与抗长程漂移",
          gain_en: "Clean, stable rollouts",
          gain_zh: "防止网格伪影与漂移",
          desc_en: "Use realizable targets in R-OPSD to stop 16px lattice reward hacking, fix first-frame mismatch in HPSD, separate content from drift in DECODE and OPSD-V, and keep benign prompts intact during erasure in AC-OPD.",
          desc_zh: "R-OPSD 用可实现目标消除 16px 网格奖励劫持，HPSD 避免首帧条件错配，DECODE 和 OPSD-V 压住长视频漂移，AC-OPD 在擦除概念时守住正常画质。",
          papers: ["r_opsd", "hpsd", "decode_video", "opsd_v", "ac_opd"],
        },
      ],
    },
  ];

  const byId = new Map(DATA.papers.map((p) => [p.id, p]));
  const EDGES = DATA.lineage_edges || [];

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderTex(tex) {
    if (window.katex && typeof window.katex.renderToString === "function") {
      try {
        return window.katex.renderToString(String(tex || ""), {
          throwOnError: false,
          strict: "ignore",
          displayMode: false,
        });
      } catch (_e) {
        return esc(tex);
      }
    }
    return esc(tex);
  }

  function renderInlineMath(str) {
    const s = String(str ?? "");
    if (!s.includes("$")) return esc(s);
    const parts = s.split(/(\$[^$]+\$)/g);
    return parts
      .map((part) => {
        if (part.length > 2 && part.startsWith("$") && part.endsWith("$")) {
          return renderTex(part.slice(1, -1));
        }
        return esc(part);
      })
      .join("");
  }

  function plainMath(str) {
    return String(str ?? "")
      .replace(/\$([^$]+)\$/g, (_, inner) =>
        inner
          .replace(/\\mathrm\{([^}]*)\}/g, "$1")
          .replace(/\\text\{([^}]*)\}/g, "$1")
          .replace(/\\pi\s*\^2/g, "π²")
          .replace(/\\pi\b/g, "π")
          .replace(/\\tau\b/g, "τ")
          .replace(/\\alpha\b/g, "α")
          .replace(/\\beta\b/g, "β")
          .replace(/\\lambda\b/g, "λ")
          .replace(/\\times\b/g, "×")
          .replace(/[_^{}]/g, "")
          .trim()
      );
  }

  function t(en, zh) {
    return state.lang === "zh" ? zh : en;
  }

  function getEra(dateStr) {
    if (!dateStr) return "2026 Dec";
    const m = parseInt(dateStr.slice(5, 7) || "12", 10);
    if (m <= 5) return "2026 Mar–May";
    if (m <= 7) return "2026 Jun–Jul";
    if (m === 8) return "2026 Aug";
    if (m === 9) return "2026 Sep";
    if (m === 10) return "2026 Oct";
    if (m === 11) return "2026 Nov";
    return "2026 Dec";
  }

  function venueClass(v) {
    const s = (v || "").toLowerCase();
    if (s.includes("neurips") || s.includes("iclr") || s.includes("icml")) return "v-top";
    if (s.includes("cvpr") || s.includes("iccv") || s.includes("eccv") || s.includes("acl") || s.includes("emnlp") || s.includes("corl") || s.includes("rss")) return "v-conf";
    return "v-arxiv";
  }

  /* ---------- Language Sync ---------- */
  function initI18nSnapshots() {
    $$("[data-zh]").forEach((el) => {
      if (!el.dataset.enHtml) el.dataset.enHtml = el.innerHTML;
    });
    ["#search-input", "#lineage-jump-input"].forEach((sel) => {
      const inp = $(sel);
      if (inp && !inp.dataset.placeholderEn) inp.dataset.placeholderEn = inp.placeholder;
    });
  }

  function applyLanguage() {
    document.documentElement.lang = state.lang === "zh" ? "zh-CN" : "en";
    $$(".language-toggle button").forEach((btn) => {
      btn.setAttribute("aria-pressed", String(btn.dataset.language === state.lang));
    });
    $$("[data-zh]").forEach((el) => {
      el.innerHTML = state.lang === "zh" ? el.dataset.zh : el.dataset.enHtml;
    });
    ["#search-input", "#lineage-jump-input"].forEach((sel) => {
      const inp = $(sel);
      if (inp) inp.placeholder = state.lang === "zh" ? inp.dataset.placeholderZh : inp.dataset.placeholderEn;
    });
    populateSelects();
    populateLineageDatalist();
    renderStats();
    renderOrgsCloud();
    renderParadigmBlueprint();
    renderParadigmDetail();
    renderLineageGraph("#lineage-canvas-wrap");
    renderLineageInspector();
    renderSupportCards();
    renderTimelineChart();
    renderMatrixChart();
    renderObjectiveBars();
    renderExplorer();
    renderPlaybook();
    renderRefTable();
    renderAxesAndQuestions();
    const upd = $("#footer-updated");
    if (upd) {
      upd.textContent = t(`Last literature check: ${DATA.last_updated}`, `最近文献核验：${DATA.last_updated}`);
    }
  }

  /* ---------- Headline Stats ---------- */
  function renderStats() {
    const papers = DATA.papers;
    const orgSet = new Set(papers.map((p) => p.org_group).filter(Boolean));
    const codeCnt = papers.filter((p) => p.github_url).length;
    const dirCnt = EDGES.filter((e) => e.kind === "direct").length;
    const brCnt = EDGES.filter((e) => e.kind === "bridge").length;

    const cards = [
      {
        num: `${papers.length}`,
        label: t(
          `Audited Diffusion OPD papers across image, language, video, and robotics`,
          `逐篇核验的扩散模型 OPD 论文，覆盖图像、语言、视频与机器人`
        ),
      },
      {
        num: `${EDGES.length}`,
        label: t(
          `Paper connections across ${dirCnt} direct follow-ups and ${brCnt} cross-field links`,
          `论文演化连线，含 ${dirCnt} 条同方向延续与 ${brCnt} 条跨模态迁移`
        ),
      },
      {
        num: `${orgSet.size}`,
        label: t(
          `Universities and labs verified directly from paper headers`,
          `逐篇核验自论文首页的高校与研究机构`
        ),
      },
      {
        num: `${codeCnt}`,
        label: t(
          `Open-source code repositories verified from official links`,
          `已核验官方链接的开源代码仓库`
        ),
      },
    ];

    $("#headline-stats").innerHTML = cards
      .map((c) => `<div class="stat-card"><b>${esc(c.num)}</b><span>${esc(c.label)}</span></div>`)
      .join("");
  }

  /* ---------- Real Per-Paper Institutions Filter Cloud ---------- */
  function getOrgGroups() {
    const map = new Map();
    DATA.papers.forEach((p) => {
      const g = p.org_group;
      if (!g) return;
      if (!map.has(g)) map.set(g, { name: g, logo: p.org_logo, count: 0 });
      map.get(g).count += 1;
    });
    return Array.from(map.values()).sort((a, b) => b.count - a.count || a.name.localeCompare(b.name));
  }

  function renderOrgsCloud() {
    const cloud = $("#orgs-cloud");
    if (!cloud) return;
    const groups = getOrgGroups();
    const lbl = $("#orgs-total-label");
    if (lbl) lbl.textContent = t(`Top 26 of ${groups.length} institutions`, `共 ${groups.length} 家主导单位（展示前 26）`);
    cloud.innerHTML = groups
      .slice(0, 26)
      .map((g) => {
        const active = state.orgGroup === g.name;
        return `
          <button type="button" class="org-filter-chip" data-org-chip="${esc(g.name)}" aria-pressed="${active}">
            <img src="${logoSrc(g.logo)}" alt="${esc(g.name)}">
            <span>${esc(g.name)}</span>
            <span class="org-cnt">${g.count}</span>
          </button>`;
      })
      .join("");

    $$("[data-org-chip]", cloud).forEach((btn) => {
      btn.addEventListener("click", () => {
        const org = btn.dataset.orgChip;
        const already = state.orgGroup === org;
        resetAllFilters();
        if (!already) state.orgGroup = org;
        syncControlInputs();
        renderOrgsCloud();
        renderExplorer();
        if (!already) $("#explorer").scrollIntoView({ behavior: "smooth" });
      });
    });
  }

  /* ---------- Tooltip Helper ---------- */
  const tipEl = $("#chart-tip");
  function showTip(evt, text) {
    if (!tipEl) return;
    tipEl.textContent = text;
    tipEl.hidden = false;
    const pad = 14;
    const x = Math.min(window.innerWidth - tipEl.offsetWidth - pad, evt.clientX + 14);
    const y = Math.min(window.innerHeight - tipEl.offsetHeight - pad, evt.clientY + 14);
    tipEl.style.left = Math.max(pad, x) + "px";
    tipEl.style.top = Math.max(pad, y) + "px";
  }
  function hideTip() {
    if (tipEl) tipEl.hidden = true;
  }

  /* =========================================================================
   * FIG 0: INTERACTIVE 6-STAGE DIFFUSION OPD PARADIGM BLUEPRINT
   * ========================================================================= */
  function getStagePaperSet(stage) {
    const set = new Set();
    stage.opts.forEach((opt) => {
      if (state.paradigmLens === "all" || opt.lens.includes(state.paradigmLens)) {
        opt.papers.forEach((id) => {
          if (byId.has(id)) set.add(id);
        });
      }
    });
    return Array.from(set);
  }

  function renderParadigmBlueprint() {
    const wrap = $("#paradigm-canvas-wrap");
    if (!wrap) return;

    const W = 1220, H = 438;
    const boxW = 348, boxH = 176;
    const lens = state.paradigmLens;

    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Interactive Diffusion OPD Paradigm Blueprint">
      <defs>
        <marker id="pd-arr-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto"><path d="M0 1 L9 5 L0 9 Z" fill="#125c4b"/></marker>
        <marker id="pd-arr-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto"><path d="M0 1 L9 5 L0 9 Z" fill="#1a73e8"/></marker>
        <marker id="pd-arr-p" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto"><path d="M0 1 L9 5 L0 9 Z" fill="#6e3fa9"/></marker>
        <marker id="pd-arr-o" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto"><path d="M0 1 L9 5 L0 9 Z" fill="#c6761f"/></marker>
        <marker id="pd-arr-r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto"><path d="M0 1 L9 5 L0 9 Z" fill="#b5473c"/></marker>
        <marker id="pd-arr-t" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto"><path d="M0 1 L9 5 L0 9 Z" fill="#0f766e"/></marker>
      </defs>`;

    svg += `
      <path class="pd-flow" d="M 384 110 L 430 110" stroke="#125c4b" stroke-width="2.6" marker-end="url(#pd-arr-g)"/>
      <foreignObject x="388" y="83" width="40" height="22">
        <div xmlns="http://www.w3.org/1999/xhtml" class="svg-arrow-math" style="color:#125c4b">${renderTex("z_k")}</div>
      </foreignObject>

      <path class="pd-flow" d="M 784 110 L 830 110" stroke="#1a73e8" stroke-width="2.6" marker-end="url(#pd-arr-b)"/>
      <text x="807" y="99" text-anchor="middle" font-size="10.2" font-weight="700" fill="#1a73e8">${esc(t("query", "查询"))}</text>

      <path class="pd-flow" d="M 1010 198 L 1010 238" stroke="#6e3fa9" stroke-width="2.6" marker-end="url(#pd-arr-p)"/>
      <rect x="1020" y="208" width="84" height="22" rx="11" fill="#f5effc" stroke="#d9c6f4"/>
      <foreignObject x="1020" y="208" width="84" height="22">
        <div xmlns="http://www.w3.org/1999/xhtml" class="svg-arrow-math" style="color:#6e3fa9">${renderTex("u_k / s_T")}</div>
      </foreignObject>

      <path class="pd-flow" d="M 836 332 L 790 332" stroke="#c6761f" stroke-width="2.6" marker-end="url(#pd-arr-o)"/>
      <foreignObject x="792" y="305" width="40" height="22">
        <div xmlns="http://www.w3.org/1999/xhtml" class="svg-arrow-math" style="color:#c6761f">${renderTex("\\tilde{u}_k")}</div>
      </foreignObject>

      <path class="pd-flow" d="M 436 332 L 390 332" stroke="#b5473c" stroke-width="2.6" marker-end="url(#pd-arr-r)"/>
      <foreignObject x="386" y="305" width="52" height="22">
        <div xmlns="http://www.w3.org/1999/xhtml" class="svg-arrow-math" style="color:#b5473c">${renderTex("\\nabla_\\theta\\mathcal{L}")}</div>
      </foreignObject>

      <path class="pd-flow" d="M 210 244 L 210 204" stroke="#0f766e" stroke-width="2.6" marker-end="url(#pd-arr-t)"/>
      <rect x="64" y="208" width="138" height="22" rx="11" fill="#ecf8f7" stroke="#b9e2de"/>
      <foreignObject x="64" y="208" width="138" height="22">
        <div xmlns="http://www.w3.org/1999/xhtml" class="svg-arrow-math" style="color:#0f766e">${renderTex(t("\\theta_{\\mathrm{new}} \\to \\text{rollout}", "\\theta_{\\mathrm{new}} \\to \\text{新一轮采样}"))}</div>
      </foreignObject>

      <rect x="400" y="206" width="420" height="26" rx="13" fill="#ffffff" stroke="#d8e4e0" stroke-width="1.2"/>
      <text x="610" y="222.5" text-anchor="middle" font-size="10.5" font-weight="700" fill="#3c4043" letter-spacing="0.2">${esc(t("DIFFUSION OPD CLOSED LOOP · Click any stage or optimization pill", "扩散模型 ON-POLICY 闭环全景 · 点击任意模块或优化胶囊查看详情"))}</text>
    `;

    PARADIGM_STAGES.forEach((st) => {
      const { x, y } = st.pos;
      const isAct = state.activeStage === st.id;
      const formula = st.formula[lens] || st.formula.all;
      const stagePapers = getStagePaperSet(st);

      svg += `<g class="pd-stage ${isAct ? "is-active" : ""}" data-pd-stage="${st.id}" tabindex="0" role="button" aria-label="${esc(t(st.title_en, st.title_zh))}">
        <rect class="stage-box" x="${x}" y="${y}" width="${boxW}" height="${boxH}" rx="12" fill="${isAct ? st.tint : "#ffffff"}" stroke="${isAct ? st.color : "#d6dde3"}" stroke-width="${isAct ? 2.4 : 1.3}"/>
        <rect x="${x}" y="${y}" width="${boxW}" height="6" rx="3" fill="${st.color}"/>
        <text x="${x + 14}" y="${y + 29}" font-size="13.0" font-weight="700" fill="${st.color}">${st.num} ${esc(t(st.title_en, st.title_zh))}</text>
        <rect x="${x + boxW - 58}" y="${y + 14}" width="44" height="19" rx="9.5" fill="${st.color}" fill-opacity="0.12"/>
        <text x="${x + boxW - 36}" y="${y + 27}" text-anchor="middle" font-size="10" font-weight="700" fill="${st.color}">${stagePapers.length} ${esc(t("p.", "篇"))}</text>

        <rect x="${x + 14}" y="${y + 38}" width="${boxW - 28}" height="27" rx="6" fill="#f8f9fa" stroke="#e6eaee"/>
        <foreignObject x="${x + 16}" y="${y + 39}" width="${boxW - 32}" height="25" pointer-events="none">
          <div xmlns="http://www.w3.org/1999/xhtml" class="svg-math-bar">${renderTex(formula)}</div>
        </foreignObject>
      `;

      st.opts.forEach((opt, oi) => {
        const py = y + 71 + oi * 32;
        const pw = boxW - 28;
        const lensMatch = lens === "all" || opt.lens.includes(lens);
        const optSel = isAct && state.activeOptKey === opt.key;
        const pillOpacity = lensMatch ? 1 : 0.35;
        const gainTxt = t(opt.gain_en, opt.gain_zh);
        const pillTxt = t(opt.pill_en, opt.pill_zh);

        svg += `<g class="pd-opt-pill" data-pd-stage="${st.id}" data-pd-opt="${opt.key}" opacity="${pillOpacity}">
          <rect x="${x + 14}" y="${py}" width="${pw}" height="26" rx="7" fill="${optSel ? st.color : "#ffffff"}" stroke="${optSel ? st.color : "#dce2e8"}" stroke-width="${optSel ? 1.5 : 1}"/>
          <circle cx="${x + 25}" cy="${py + 13}" r="3.5" fill="${optSel ? "#ffffff" : st.color}"/>
          <text x="${x + 34}" y="${py + 16.5}" font-size="10.4" font-weight="600" fill="${optSel ? "#ffffff" : "#202124"}">${esc(pillTxt.length > 26 ? pillTxt.slice(0, 25) + "…" : pillTxt)}</text>
          <rect x="${x + pw - 96}" y="${py + 4}" width="102" height="18" rx="9" fill="${optSel ? "rgba(255,255,255,0.22)" : st.tint}"/>
          <text x="${x + pw - 45}" y="${py + 16}" text-anchor="middle" font-size="9.1" font-weight="700" fill="${optSel ? "#ffffff" : st.color}">${esc(gainTxt.length > 17 ? gainTxt.slice(0, 16) + "…" : gainTxt)}</text>
        </g>`;
      });

      svg += `</g>`;
    });

    svg += `</svg>`;
    wrap.innerHTML = svg;

    $$(".pd-opt-pill", wrap).forEach((el) => {
      el.addEventListener("click", (e) => {
        e.stopPropagation();
        state.activeStage = el.dataset.pdStage;
        state.activeOptKey = el.dataset.pdOpt;
        renderParadigmBlueprint();
        renderParadigmDetail();
      });
    });

    $$(".pd-stage", wrap).forEach((el) => {
      el.addEventListener("click", () => {
        state.activeStage = el.dataset.pdStage;
        state.activeOptKey = null;
        renderParadigmBlueprint();
        renderParadigmDetail();
      });
    });
  }

  function renderParadigmDetail() {
    const panel = $("#paradigm-detail");
    if (!panel) return;
    const st = PARADIGM_STAGES.find((s) => s.id === state.activeStage) || PARADIGM_STAGES[0];
    const lens = state.paradigmLens;
    const formula = st.formula[lens] || st.formula.all;
    const stagePaperIds = getStagePaperSet(st);

    panel.innerHTML = `
      <div class="pd-detail-head">
        <div style="flex:1;min-width:260px">
          <div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px">
            <span class="pd-stage-badge" style="background:${st.color}">${st.num} ${esc(t(st.title_en, st.title_zh))}</span>
            <span class="pd-formula-chip">${renderTex(formula)}</span>
          </div>
          <h3 class="pd-detail-title">${esc(t(`Optimizations in Stage ${st.num}`, `环节 ${st.num} 的核心扩散优化方法`))}</h3>
          <p class="pd-detail-desc">${renderInlineMath(t(st.desc_en, st.desc_zh))}</p>
        </div>
        <button type="button" class="mini-btn" id="pd-locate-stage-btn" style="padding:7px 12px;font-size:12px">
          ${esc(t(`Show ${stagePaperIds.length} papers below`, `在下方查看这 ${stagePaperIds.length} 篇`))}
        </button>
      </div>

      <div class="pd-opts-grid">
        ${st.opts
          .map((opt) => {
            const lensMatch = lens === "all" || opt.lens.includes(lens);
            const hl = state.activeOptKey === opt.key;
            return `
              <div class="pd-opt-card ${hl ? "is-highlighted" : ""}" style="${lensMatch ? "" : "opacity:0.48"}">
                <div class="pd-opt-card-top">
                  <h4>${esc(t(opt.pill_en, opt.pill_zh))}</h4>
                  <span class="pd-opt-gain" style="background:${st.tint};color:${st.color}">${esc(t(opt.gain_en, opt.gain_zh))}</span>
                </div>
                <p>${renderInlineMath(t(opt.desc_en, opt.desc_zh))}</p>
                <div class="pd-paper-chips">
                  ${opt.papers
                    .map((pid) => {
                      const p = byId.get(pid);
                      if (!p) return "";
                      return `<button type="button" class="pd-paper-chip" data-pd-paper="${esc(p.id)}" title="${esc(p.org + " · " + plainMath(p.title))}">
                        <img src="${logoSrc(p.org_logo)}" alt="${esc(p.org_group || "")}">
                        <span>${renderInlineMath(shortGraphLabel(p))}</span>
                      </button>`;
                    })
                    .join("")}
                </div>
              </div>`;
          })
          .join("")}
      </div>
    `;

    $$("[data-pd-paper]", panel).forEach((btn) => {
      btn.addEventListener("click", () => jumpToPaperInGraph(btn.dataset.pdPaper));
    });

    const locBtn = $("#pd-locate-stage-btn");
    if (locBtn) {
      locBtn.addEventListener("click", () => {
        resetAllFilters();
        state.stageFilterIds = new Set(stagePaperIds);
        state.stageFilterLabel = t(`${st.num} ${st.title_en}`, `${st.num} ${st.title_zh}`);
        syncControlInputs();
        renderOrgsCloud();
        renderExplorer();
        $("#explorer").scrollIntoView({ behavior: "smooth" });
      });
    }
  }

  /* =========================================================================
   * FIG 1: SCALABLE MULTI-VIEW 185-PAPER DIFFUSION OPD LINEAGE ATLAS (DAG)
   * ========================================================================= */
  function populateLineageDatalist() {
    const dl = $("#lineage-paper-datalist");
    if (!dl) return;
    dl.innerHTML = DATA.papers
      .map((p) => `<option value="${esc(plainMath(p.short_name))} (${esc(p.arxiv_id || p.id)})">`)
      .join("");
  }

  function jumpToPaperInGraph(pid) {
    const p = byId.get(pid);
    if (!p) return;
    state.selectedPaperId = pid;
    // Choose the cleanest view containing this paper
    if (state.lineageFocus === "core" && !LANDMARK_IDS.has(pid)) {
      state.lineageFocus = p.modality_bucket;
    } else if (
      state.lineageFocus !== "all" &&
      state.lineageFocus !== "core" &&
      state.lineageFocus !== p.modality_bucket
    ) {
      state.lineageFocus = p.modality_bucket;
    }
    $$("#lineage-focus-tabs button").forEach((b) =>
      b.setAttribute("aria-pressed", String(b.dataset.lfocus === state.lineageFocus))
    );
    renderLineageGraph("#lineage-canvas-wrap");
    renderLineageInspector();
    $("#lineage").scrollIntoView({ behavior: "smooth" });
  }

  function shortGraphLabel(p) {
    const map = {
      prefix_opd: "PrefixOPD",
      self_future_d_opsd: "d-OPSD (Luo)",
      dopsd_text: "dOPSD (Dat)",
      outcome_routed_dlm: "Outcome DLM",
      wam_opd_joint: "WAM-OPD (Yang)",
      wam_opd_pwtr: "WAM-OPD (Liu)",
      lens_more: "Lens-MoRE",
      rethinking_dlm_kd: "Rethink DLM KD",
      dual_teacher_mi: "Dual-T MI-OPD",
      mt_flow_vla_opd: "2-Lvl VLA OPD",
      outcome_or_process: "Outcome/Proc.",
      pad_vla: "PAD (VLA)",
      compress_remember: "CompressMem",
      static_to_dynamic: "Static→Dyn",
    };
    return map[p.id] || p.short_name;
  }

  function getGraphColumnIndex(dateStr) {
    const d = dateStr || "2026-12-01";
    const m = parseInt(d.slice(5, 7) || "12", 10);
    if (m <= 5) return 0;  // 2026 Mar-May
    if (m <= 7) return 1;  // 2026 Jun-Jul
    if (m === 8) return 2; // 2026 Aug
    if (m === 9) return 3; // 2026 Sep
    if (m === 10) return 4;// 2026 Oct
    if (m === 11) return 5;// 2026 Nov
    return 6;              // 2026 Dec
  }

  function getLineageClosure(seedId, allowedSet) {
    const upNodes = new Set();
    const downNodes = new Set();
    const litEdges = new Set();

    const walkUp = (id) => {
      EDGES.forEach((e, idx) => {
        if (!state.showBridges && e.kind === "bridge") return;
        if (allowedSet && (!allowedSet.has(e.from) || !allowedSet.has(e.to))) return;
        if (e.to === id) {
          litEdges.add(idx);
          if (!upNodes.has(e.from)) {
            upNodes.add(e.from);
            walkUp(e.from);
          }
        }
      });
    };
    const walkDown = (id) => {
      EDGES.forEach((e, idx) => {
        if (!state.showBridges && e.kind === "bridge") return;
        if (allowedSet && (!allowedSet.has(e.from) || !allowedSet.has(e.to))) return;
        if (e.from === id) {
          litEdges.add(idx);
          if (!downNodes.has(e.to)) {
            downNodes.add(e.to);
            walkDown(e.to);
          }
        }
      });
    };
    walkUp(seedId);
    walkDown(seedId);
    const litNodes = new Set([seedId, ...upNodes, ...downNodes]);
    return { litNodes, litEdges, upNodes, downNodes };
  }

  function getVisibleGraphSpec() {
    const f = state.lineageFocus;
    if (f === "core") {
      const visiblePapers = DATA.papers.filter((p) => LANDMARK_IDS.has(p.id));
      return { visiblePapers, visibleLanes: SWIMLANES, mode: "core" };
    }
    if (f === "all") {
      return { visiblePapers: DATA.papers, visibleLanes: SWIMLANES, mode: "all" };
    }
    // Single-lane deep dive: show ALL papers in that lane!
    const lane = SWIMLANES.find((l) => l.id === f) || SWIMLANES[0];
    const visiblePapers = DATA.papers.filter((p) => p.modality_bucket === lane.id);
    return { visiblePapers, visibleLanes: [lane], mode: "single" };
  }

  function buildLineageSvgHtml() {
    const { visiblePapers, visibleLanes, mode } = getVisibleGraphSpec();
    const visibleSet = new Set(visiblePapers.map((p) => p.id));

    const COL_HEADERS = [
      { en: "2026 Mar–May Origins", zh: "2026 3–5月 起步" },
      { en: "2026 Jun–Jul Core", zh: "2026 6–7月 核心" },
      { en: "2026 Aug Surge", zh: "2026 8月 扩展" },
      { en: "2026 Sep", zh: "2026 9月" },
      { en: "2026 Oct", zh: "2026 10月" },
      { en: "2026 Nov", zh: "2026 11月" },
      { en: "2026 Dec", zh: "2026 12月" },
    ];

    const laneX = 12, laneW = 128;
    const colX0 = 150, colStep = 148;
    const nodeW = 132, nodeH = 30, rowH = 38, lanePadY = 12, laneGap = 10;
    const W = colX0 + COL_HEADERS.length * colStep + 14;

    // Group visible papers into (laneId, colIdx), sorting deterministically (WorldBench/featured first, then date)
    const buckets = new Map();
    visibleLanes.forEach((ln) => {
      for (let c = 0; c < COL_HEADERS.length; c++) buckets.set(`${ln.id}|${c}`, []);
    });

    visiblePapers.forEach((p) => {
      const c = getGraphColumnIndex(p.first_date);
      const key = `${p.modality_bucket}|${c}`;
      if (buckets.has(key)) buckets.get(key).push(p);
    });

    // Sort each cell & compute required rows per lane
    const laneRows = {};
    visibleLanes.forEach((ln) => {
      let maxR = 1;
      for (let c = 0; c < COL_HEADERS.length; c++) {
        const arr = buckets.get(`${ln.id}|${c}`);
        arr.sort((a, b) => {
          const wa = a.worldbench_series ? 0 : LANDMARK_IDS.has(a.id) ? 1 : 2;
          const wb = b.worldbench_series ? 0 : LANDMARK_IDS.has(b.id) ? 1 : 2;
          if (wa !== wb) return wa - wb;
          return (a.first_date || "").localeCompare(b.first_date || "") || a.short_name.localeCompare(b.short_name);
        });
        if (arr.length > maxR) maxR = arr.length;
      }
      laneRows[ln.id] = maxR;
    });

    let curY = 36;
    const laneBands = {};
    visibleLanes.forEach((ln) => {
      const rows = laneRows[ln.id];
      const h = lanePadY * 2 + rows * rowH - (rowH - nodeH);
      laneBands[ln.id] = { ...ln, y: curY, h, rows };
      curY += h + laneGap;
    });
    const H = curY + 8;

    // Assign collision-free coordinates for EVERY visible node!
    const coords = {};
    visibleLanes.forEach((ln) => {
      const band = laneBands[ln.id];
      for (let c = 0; c < COL_HEADERS.length; c++) {
        const arr = buckets.get(`${ln.id}|${c}`);
        arr.forEach((p, r) => {
          const x = colX0 + c * colStep;
          const y = band.y + lanePadY + r * rowH;
          coords[p.id] = { x, y, w: nodeW, h: nodeH, cx: x + nodeW / 2, cy: y + nodeH / 2, lane: ln.id, col: c };
        });
      }
    });

    const activeSeed = state.hoveredPaperId;
    let hasFocus = false;
    let litNodes = null;
    let litEdges = null;
    if (activeSeed && coords[activeSeed]) {
      hasFocus = true;
      const cl = getLineageClosure(activeSeed, visibleSet);
      litNodes = cl.litNodes;
      litEdges = cl.litEdges;
    }

    let svg = `<svg class="${hasFocus ? "has-focus" : ""}" viewBox="0 0 ${W} ${H}" style="min-width:${Math.min(W, 1180)}px" role="img" aria-label="Diffusion OPD Paradigm Lineage Graph">
      <defs>
        <marker id="lg-arr-dir" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto"><path d="M0 1.2 L8.8 5 L0 8.8 Z" fill="#6b7280"/></marker>
        <marker id="lg-arr-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto"><path d="M0 1.2 L8.8 5 L0 8.8 Z" fill="#1a73e8"/></marker>
        <marker id="lg-arr-lit" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1.2 L8.8 5 L0 8.8 Z" fill="#125c4b"/></marker>
      </defs>`;

    COL_HEADERS.forEach((ch, ci) => {
      const cx = colX0 + ci * colStep + nodeW / 2;
      svg += `<line x1="${cx}" y1="30" x2="${cx}" y2="${H - 8}" stroke="#f1f3f4" stroke-width="1" stroke-dasharray="3 3"/>`;
      svg += `<text x="${cx}" y="20" text-anchor="middle" font-size="10.0" font-weight="700" fill="#5f6368" letter-spacing="0.15">${esc(t(ch.en, ch.zh))}</text>`;
    });

    visibleLanes.forEach((ln) => {
      const b = laneBands[ln.id];
      const cnt = visiblePapers.filter((p) => p.modality_bucket === ln.id).length;
      svg += `<rect x="${laneX}" y="${b.y}" width="${W - laneX * 2}" height="${b.h}" rx="10" fill="${b.bg}" stroke="${b.color}" stroke-opacity="0.18" stroke-width="1"/>`;
      svg += `<rect x="${laneX}" y="${b.y}" width="4.5" height="${b.h}" rx="2" fill="${b.color}"/>`;
      const labels = state.lang === "zh" ? b.zh : b.en;
      const midY = b.y + b.h / 2;
      svg += `<text x="${laneX + 13}" y="${midY - 8}" font-size="11.0" font-weight="700" fill="${b.color}">${esc(labels[0])}</text>`;
      svg += `<text x="${laneX + 13}" y="${midY + 6}" font-size="11.0" font-weight="700" fill="${b.color}">${esc(labels[1])}</text>`;
      svg += `<text x="${laneX + 13}" y="${midY + 20}" font-size="9.5" font-weight="600" fill="#5f6368">${cnt} ${esc(t("papers", "篇"))}</text>`;
    });

    // Directed Bezier Edges
    const baseEdgeOpacity = mode === "all" ? 0.22 : 0.34;
    EDGES.forEach((e, idx) => {
      if (!state.showBridges && e.kind === "bridge") return;
      const a = coords[e.from];
      const b = coords[e.to];
      if (!a || !b) return;
      const isLit = litEdges ? litEdges.has(idx) : false;
      const isBridge = e.kind === "bridge";

      let d;
      if (a.col === b.col) {
        const sy = b.cy > a.cy ? a.y + a.h : a.y;
        const ty = b.cy > a.cy ? b.y : b.y + b.h;
        d = `M${a.cx},${sy} C${a.cx + 12},${(sy + ty) / 2} ${b.cx + 12},${(sy + ty) / 2} ${b.cx},${ty}`;
      } else if (a.col < b.col) {
        const sx = a.x + a.w;
        const sy = a.cy;
        const tx = b.x;
        const ty = b.cy;
        const dx = Math.max(22, (tx - sx) * 0.46);
        d = `M${sx},${sy} C${sx + dx},${sy} ${tx - dx},${ty} ${tx},${ty}`;
      } else {
        const sx = a.x;
        const sy = a.cy;
        const tx = b.x + b.w;
        const ty = b.cy;
        const dx = Math.max(22, (sx - tx) * 0.46);
        d = `M${sx},${sy} C${sx - dx},${sy} ${tx + dx},${ty} ${tx},${ty}`;
      }

      const stroke = isLit ? (isBridge ? "#1a73e8" : "#125c4b") : (isBridge ? "#1a73e8" : "#80868b");
      const opacity = isLit ? 0.95 : (isBridge ? baseEdgeOpacity * 0.9 : baseEdgeOpacity);
      const sw = isLit ? 2.2 : (isBridge ? 1.15 : 1.25);
      const dash = isBridge ? 'stroke-dasharray="4 3"' : "";
      const marker = isLit ? (isBridge ? "url(#lg-arr-br)" : "url(#lg-arr-lit)") : (isBridge ? "url(#lg-arr-br)" : "url(#lg-arr-dir)");

      svg += `<path class="lg-edge ${isBridge ? "is-bridge" : ""} ${isLit ? "is-lit" : ""}" data-edge="${idx}" d="${d}" stroke="${stroke}" stroke-width="${sw}" opacity="${opacity}" ${dash} marker-end="${marker}"/>`;
    });

    // Paper Nodes
    visiblePapers.forEach((p) => {
      const c = coords[p.id];
      if (!c) return;
      const supCol = (SUPPORT_META[p.support_bucket] || SUPPORT_META.student_state).color;
      const isLit = litNodes ? litNodes.has(p.id) : false;
      const isSel = state.selectedPaperId === p.id;
      const isWb = !!p.worldbench_series;
      const lbl = shortGraphLabel(p);
      const ym = (p.first_date || "2026").slice(2, 7).replace("-", ".");

      const cls = `lg-node ${isLit ? "is-lit" : ""} ${isSel ? "is-selected" : ""}`;
      const borderCol = isSel ? "#125c4b" : isWb ? "#125c4b" : "#d7dce2";
      const borderW = isSel ? 2.2 : isWb ? 1.5 : 1;
      const bgFill = isSel ? "#edf7f4" : isWb ? "#f7fcf9" : "#ffffff";
      const isWideLogo = p.org_logo === "orgs/seed_badge.png";
      const imgX = isWideLogo ? c.x + 6.5 : c.x + 7.5;
      const imgY = isWideLogo ? c.y + 8.5 : c.y + 7;
      const imgW = isWideLogo ? 23 : 15;
      const imgH = isWideLogo ? 13 : 15;
      const txtX = isWideLogo ? c.x + 32.5 : c.x + 26;
      const maxTitleChars = isWideLogo ? 14 : 15;
      const orgShortMap = {
        "ByteDance Seed": "Seed",
        "Alibaba / Qwen": "Alibaba",
        "Adobe Research": "Adobe",
        "Univ. Melbourne": "Melbourne",
        "Nanjing Univ.": "Nanjing",
        "Peking Univ.": "PKU",
        "Northeastern": "NEU",
        "Univ. Exeter": "Exeter",
        "Seoul Nat. Univ.": "SNU",
        "Georgia Tech": "GaTech",
        "Microsoft Res.": "MSR",
        "Fudan Univ.": "Fudan",
        "JD / Joy Future": "JD",
        "CAS / CASIA": "CASIA",
      };
      const orgLbl = orgShortMap[p.org_group] || (p.org_group || "").slice(0, 12);
      const dispTitle = plainMath(lbl);

      svg += `<g class="${cls}" data-node-id="${esc(p.id)}" tabindex="0" role="button" aria-label="${esc(plainMath(p.short_name))}">
        <rect class="node-bg" x="${c.x}" y="${c.y}" width="${c.w}" height="${c.h}" rx="6.5" fill="${bgFill}" stroke="${borderCol}" stroke-width="${borderW}"/>
        <rect x="${c.x}" y="${c.y}" width="3.8" height="${c.h}" rx="2" fill="${supCol}"/>
        <image href="${logoSrc(p.org_logo)}" x="${imgX}" y="${imgY}" width="${imgW}" height="${imgH}" preserveAspectRatio="xMidYMid meet"/>
        <text x="${txtX}" y="${c.y + 14.5}" font-size="9.8" font-weight="700" fill="#202124">${esc(dispTitle.length > maxTitleChars ? dispTitle.slice(0, maxTitleChars - 1) + "…" : dispTitle)}</text>
        <text x="${txtX}" y="${c.y + 24.8}" font-size="8.0" fill="#5f6368">${esc(orgLbl)} · ${esc(ym)}</text>
      </g>`;
    });

    svg += `</svg>`;
    return svg;
  }

  function renderLineageGraph(containerSel) {
    const wrap = $(containerSel);
    if (!wrap) return;
    wrap.innerHTML = buildLineageSvgHtml();
    bindLineageEvents(wrap);
  }

  function bindLineageEvents(wrap) {
    const svgEl = $("svg", wrap);
    if (!svgEl) return;
    const { visiblePapers } = getVisibleGraphSpec();
    const visibleSet = new Set(visiblePapers.map((p) => p.id));

    $$(".lg-node", wrap).forEach((g) => {
      const pid = g.dataset.nodeId;
      const p = byId.get(pid);
      if (!p) return;

      g.addEventListener("mouseenter", () => {
        state.hoveredPaperId = pid;
        const cl = getLineageClosure(pid, visibleSet);
        svgEl.classList.add("has-focus");
        $$(".lg-node", svgEl).forEach((n) => n.classList.toggle("is-lit", cl.litNodes.has(n.dataset.nodeId)));
        $$(".lg-edge", svgEl).forEach((e) => e.classList.toggle("is-lit", cl.litEdges.has(Number(e.dataset.edge))));
      });

      g.addEventListener("mousemove", (evt) => {
        const upCount = EDGES.filter((e) => e.to === pid).length;
        const dnCount = EDGES.filter((e) => e.from === pid).length;
        const sup = SUPPORT_META[p.support_bucket] || SUPPORT_META.student_state;
        showTip(
          evt,
          `${plainMath(p.short_name)} · ${p.org}\n${p.venue_short} (${p.first_date}) · ${t(sup.en, sup.zh)}\n← ${upCount} ${t("upstream", "上游")} · → ${dnCount} ${t("downstream", "下游")}\n${t("Click to inspect lineage", "点击锁定查看上下游详情")}`
        );
      });

      g.addEventListener("mouseleave", () => {
        state.hoveredPaperId = null;
        hideTip();
        svgEl.classList.remove("has-focus");
        $$(".lg-node.is-lit", svgEl).forEach((n) => n.classList.remove("is-lit"));
        $$(".lg-edge.is-lit", svgEl).forEach((e) => e.classList.remove("is-lit"));
      });

      g.addEventListener("click", () => {
        state.selectedPaperId = pid;
        $$(".lg-node", svgEl).forEach((n) => n.classList.toggle("is-selected", n.dataset.nodeId === pid));
        renderLineageInspector();
      });
    });
  }

  function renderLineageInspector() {
    const p = byId.get(state.selectedPaperId) || DATA.papers[0];
    const el = $("#lineage-inspector");
    if (!p || !el) return;

    const upEdges = EDGES.filter((e) => e.to === p.id);
    const dnEdges = EDGES.filter((e) => e.from === p.id);
    const sup = SUPPORT_META[p.support_bucket] || SUPPORT_META.student_state;

    el.innerHTML = `
      <div class="inspector-top">
        <div style="flex:1;min-width:260px">
          <div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px">
            <strong style="font-size:15px;color:#202124">${renderInlineMath(p.short_name)}</strong>
            <span class="badge-ev badge-ev-${esc(p.evidence_label)}">[${esc(p.evidence_label)}]</span>
            ${renderOrgPill(p)}
            <span class="badge-meta badge-support-${esc(p.support_bucket)}">${esc(t(sup.en, sup.zh))}</span>
            <span class="venue-pill ${venueClass(p.venue_short)}">${esc(p.venue_short)} · ${esc(p.first_date)}</span>
          </div>
          <div class="inspector-title">${renderInlineMath(p.title)}</div>
          <p class="inspector-summary">${renderInlineMath(p.summary_note)}</p>
        </div>
        <div class="paper-actions">
          ${p.paper_url ? `<a class="mini-btn arxiv" href="${esc(p.paper_url)}" target="_blank" rel="noopener"><svg aria-hidden="true"><use href="#icon-arxiv"></use></svg>${p.arxiv_id ? `arXiv:${esc(p.arxiv_id)}` : "Paper"}</a>` : ""}
          ${p.website_url ? `<a class="mini-btn" href="${esc(p.website_url)}" target="_blank" rel="noopener"><svg aria-hidden="true"><use href="#icon-globe"></use></svg>${esc(t("Website", "主页"))}</a>` : ""}
          ${p.github_url ? `<a class="mini-btn code" href="${esc(p.github_url)}" target="_blank" rel="noopener"><svg aria-hidden="true"><use href="#icon-github"></use></svg>GitHub</a>` : ""}
          <button type="button" class="mini-btn" data-insp-bib="${esc(p.id)}">BibTeX</button>
          <button type="button" class="mini-btn" data-insp-locate="${esc(plainMath(p.short_name))}">${esc(t("Locate in Explorer ↓", "在文献库中定位 ↓"))}</button>
        </div>
      </div>

      <div class="inspector-links-row">
        <div class="lineage-chain-group">
          <span class="lineage-chain-label">${esc(t("Built on (Upstream ←)", "上游脉络 ←"))}</span>
          ${
            upEdges.length
              ? upEdges
                  .map((e) => {
                    const src = byId.get(e.from);
                    return src
                      ? `<button type="button" class="chain-pill up" data-jump-node="${esc(src.id)}" title="${esc(e.label)}">${renderInlineMath(src.short_name)}${e.kind === "bridge" ? " ⇢" : ""}</button>`
                      : "";
                  })
                  .join("")
              : `<span style="color:#80868b">${esc(t("Foundational root", "领域源头 / 奠基工作"))}</span>`
          }
        </div>
        <div class="lineage-chain-group">
          <span class="lineage-chain-label">${esc(t("Extends / Inspires (Downstream →)", "下游演进 →"))}</span>
          ${
            dnEdges.length
              ? dnEdges
                  .slice(0, 14)
                  .map((e) => {
                    const dst = byId.get(e.to);
                    return dst
                      ? `<button type="button" class="chain-pill" data-jump-node="${esc(dst.id)}" title="${esc(e.label)}">${renderInlineMath(dst.short_name)}${e.kind === "bridge" ? " ⇢" : ""}</button>`
                      : "";
                  })
                  .join("") + (dnEdges.length > 14 ? `<span style="font-size:11px;color:#5f6368">${esc(t(`and ${dnEdges.length - 14} more`, `另有 ${dnEdges.length - 14} 篇`))}</span>` : "")
              : `<span style="color:#80868b">${esc(t("Frontier leaf (late 2026)", "2026 最新前沿节点"))}</span>`
          }
        </div>
      </div>
    `;

    $$("[data-jump-node]", el).forEach((btn) => {
      btn.addEventListener("click", () => jumpToPaperInGraph(btn.dataset.jumpNode));
    });

    const bibBtn = $("[data-insp-bib]", el);
    if (bibBtn) bibBtn.addEventListener("click", () => openBibDialog(bibBtn.dataset.inspBib));

    const locBtn = $("[data-insp-locate]", el);
    if (locBtn) {
      locBtn.addEventListener("click", () => {
        resetAllFilters();
        state.search = locBtn.dataset.inspLocate.split(" (")[0];
        syncControlInputs();
        renderOrgsCloud();
        renderExplorer();
        $("#explorer").scrollIntoView({ behavior: "smooth" });
      });
    }
  }

  /* ---------- Support Cards ---------- */
  function renderSupportCards() {
    const counts = {};
    SUPPORT_ORDER.forEach((k) => {
      counts[k] = DATA.papers.filter((p) => p.support_bucket === k).length;
    });

    $("#support-grid").innerHTML = SUPPORT_ORDER.map((k) => {
      const m = SUPPORT_META[k];
      return `
        <button type="button" class="support-card" data-jump-support="${k}">
          <div class="support-card-head">
            <strong style="color:${m.color}">${esc(t(m.en, m.zh))}</strong>
            <span class="support-count">${counts[k]}</span>
          </div>
          <p>${esc(t(m.desc_en, m.desc_zh))}</p>
        </button>
      `;
    }).join("");

    $$("[data-jump-support]").forEach((btn) => {
      btn.addEventListener("click", () => {
        resetAllFilters();
        state.support = btn.dataset.jumpSupport;
        syncControlInputs();
        renderOrgsCloud();
        renderExplorer();
        $("#explorer").scrollIntoView({ behavior: "smooth" });
      });
    });
  }

  /* ---------- FIG 1: Timeline Stacked Bars + Cumulative Growth Curve ---------- */
  function renderTimelineChart() {
    const groupKey = state.timelineGroup === "modality" ? "modality_bucket" : "support_bucket";
    const keys = state.timelineGroup === "modality" ? MODALITY_ORDER : SUPPORT_ORDER;
    const meta = state.timelineGroup === "modality" ? MODALITY_META : SUPPORT_META;

    $("#timeline-legend").innerHTML =
      keys
        .map(
          (k) =>
            `<span class="legend-item"><span class="swatch" style="background:${meta[k].color}"></span>${esc(t(meta[k].en, meta[k].zh))}</span>`
        )
        .join("") +
      `<span class="legend-item"><span class="swatch" style="background:#202124;height:2px;width:14px;border-radius:1px"></span>${esc(t("Cumulative total", "累计总数"))}</span>`;

    let cum = 0;
    const bins = ERA_ORDER.map((era) => {
      const items = DATA.papers.filter((p) => getEra(p.first_date) === era);
      cum += items.length;
      const parts = keys.map((k) => ({
        key: k,
        count: items.filter((p) => p[groupKey] === k).length,
      }));
      return { era, total: items.length, cum, parts, items };
    });

    const maxTotal = Math.max(...bins.map((b) => b.total), 1);
    const W = 760, H = 264;
    const ml = 38, mr = 44, mt = 30, mb = 56;
    const pw = W - ml - mr;
    const ph = H - mt - mb;
    const step = pw / bins.length;
    const bw = Math.min(58, step * 0.5);

    const tickStep = maxTotal > 50 ? 20 : maxTotal > 25 ? 10 : 5;
    const yMax = Math.ceil(maxTotal / tickStep) * tickStep;
    const yScale = (v) => mt + ph - (v / yMax) * ph;
    const cMax = Math.ceil(cum / 25) * 25;
    const cScale = (v) => mt + ph - (v / cMax) * ph;

    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Diffusion OPD literature timeline">`;
    for (let v = 0; v <= yMax; v += tickStep) {
      const y = yScale(v);
      svg += `<line class="grid-line" x1="${ml}" x2="${W - mr}" y1="${y}" y2="${y}"/>`;
      svg += `<text class="axis" x="${ml - 8}" y="${y + 4}" text-anchor="end">${v}</text>`;
    }
    [0, Math.round(cMax / 2), cMax].forEach((cv) => {
      const cy = cScale(cv);
      svg += `<text class="axis" x="${W - mr + 8}" y="${cy + 4}" text-anchor="start" fill="#5f6368">${cv}</text>`;
    });

    const milestones = {
      "2026 Mar–May": ["Flow-OPD · DiffOPD", "D-OPSD · AnyFlow"],
      "2026 Jun–Jul": ["DanceOPD · OPDLM", "TOPD · OPSD-V"],
      "2026 Aug": ["DiffOPSD · STEP", "DreOPD · WAM-OPD"],
      "2026 Sep": ["d-OPD · ForkLeft", "Flow3D · FlowMap"],
      "2026 Oct": ["PhaseOPD · Focus", "NLD-Uni · FastOPD"],
      "2026 Nov": ["PrefixOPD · DexOPD", "PhysOPSD · HINT"],
      "2026 Dec": ["CARE-OPD · R-OPSD", "CrossDLM · DECODE"],
    };

    bins.forEach((b, i) => {
      const cx = ml + step * (i + 0.5);
      const x = cx - bw / 2;
      let acc = 0;
      const activeEra = state.era === b.era;
      if (activeEra) {
        svg += `<rect x="${x - 5}" y="${mt - 4}" width="${bw + 10}" height="${ph + 8}" rx="6" fill="rgba(26,115,232,0.08)" stroke="#1a73e8" stroke-width="1" stroke-dasharray="3 2"/>`;
      }
      b.parts.forEach((part) => {
        if (!part.count) return;
        const y0 = yScale(acc);
        const y1 = yScale(acc + part.count);
        const h = Math.max(2, y0 - y1);
        svg += `<rect class="mark" data-era="${esc(b.era)}" data-slice-key="${esc(part.key)}" x="${x}" y="${y1}" width="${bw}" height="${h}" rx="2.5" fill="${meta[part.key].color}"/>`;
        acc += part.count;
      });
      const ms = milestones[b.era] || ["", ""];
      const barTopY = yScale(b.total);
      const cumY = cScale(b.cum);
      const labelY = Math.abs(cumY - (barTopY - 7)) < 13 ? (cumY - 12) : (barTopY - 7);
      svg += `<text x="${cx}" y="${Math.max(14, labelY)}" text-anchor="middle" font-size="10.8" font-weight="700" fill="#202124" stroke="#ffffff" stroke-width="3" paint-order="stroke">${b.total}</text>`;
      svg += `<text class="axis" x="${cx}" y="${H - 35}" text-anchor="middle" font-weight="${activeEra ? 700 : 600}" fill="${activeEra ? "#0b57d0" : "#3c4043"}">${esc(b.era)}</text>`;
      svg += `<text x="${cx}" y="${H - 21}" text-anchor="middle" font-size="8.4" fill="#5f6368">${esc(ms[0])}</text>`;
      svg += `<text x="${cx}" y="${H - 10}" text-anchor="middle" font-size="8.4" fill="#5f6368">${esc(ms[1])}</text>`;
    });

    const pts = bins.map((b, i) => [ml + step * (i + 0.5), cScale(b.cum)]);
    const poly = pts.map((p) => p.join(",")).join(" ");
    svg += `<polyline points="${poly}" fill="none" stroke="#202124" stroke-width="1.8" stroke-dasharray="4 3" opacity="0.68"/>`;
    pts.forEach(([px, py], i) => {
      svg += `<circle cx="${px}" cy="${py}" r="3.4" fill="#ffffff" stroke="#202124" stroke-width="1.7"/>`;
      if (i === pts.length - 1) {
        svg += `<text x="${px - 14}" y="${Math.max(13, py - 12)}" text-anchor="end" font-size="10" font-weight="700" fill="#202124" stroke="#ffffff" stroke-width="3" paint-order="stroke">${esc(t(`Σ ${bins[i].cum}`, `累计 ${bins[i].cum}`))}</text>`;
      }
    });

    svg += `</svg>`;
    const container = $("#timeline-chart");
    container.innerHTML = svg;

    $$("rect.mark", container).forEach((el) => {
      const era = el.dataset.era;
      const sliceKey = el.dataset.sliceKey;
      const bin = bins.find((b) => b.era === era);
      const count = bin.parts.find((p) => p.key === sliceKey)?.count || 0;
      const names = bin.items
        .filter((p) => p[groupKey] === sliceKey)
        .slice(0, 6)
        .map((p) => p.short_name)
        .join(", ");
      const tipText = `${era} · ${t(meta[sliceKey].en, meta[sliceKey].zh)}: ${count} (Σ ${bin.cum})\n${names}${count > 6 ? " …" : ""}\n${t("Click to filter Explorer", "点击筛选下方文献库")}`;
      el.addEventListener("mousemove", (e) => showTip(e, tipText));
      el.addEventListener("mouseleave", hideTip);
      el.addEventListener("click", () => {
        resetAllFilters();
        state.era = era;
        if (state.timelineGroup === "modality") state.modality = sliceKey;
        else state.support = sliceKey;
        syncControlInputs();
        renderOrgsCloud();
        renderTimelineChart();
        renderExplorer();
        $("#explorer").scrollIntoView({ behavior: "smooth" });
      });
    });
  }

  /* ---------- FIG 2: Proportional Bubble Matrix SVG ---------- */
  function renderMatrixChart() {
    const W = 760, H = 248;
    const ml = 166, mt = 48, mr = 56, mb = 14;
    const cols = MODALITY_ORDER;
    const rows = SUPPORT_ORDER;
    const cw = (W - ml - mr) / cols.length;
    const ch = (H - mt - mb) / rows.length;

    const COL_LINES = {
      image_flow: { en: ["Image &", "Flow OPD"], zh: ["图像扩散", "与流匹配"] },
      discrete_dlm: { en: ["Discrete", "dLLM"], zh: ["离散扩散", "语言模型"] },
      video_mm: { en: ["Video &", "Multimodal"], zh: ["视频与", "多模态"] },
      robotics_3d_audio: { en: ["3D · VLA", "& Audio"], zh: ["3D · 机器人", "与语音"] },
    };

    const counts = {};
    let maxVal = 1;
    rows.forEach((r) => {
      cols.forEach((c) => {
        const n = DATA.papers.filter((p) => p.support_bucket === r && p.modality_bucket === c).length;
        counts[`${r}|${c}`] = n;
        if (n > maxVal) maxVal = n;
      });
    });

    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Supervision support by diffusion track matrix">`;
    cols.forEach((c, ci) => {
      const cx = ml + ci * cw + cw / 2;
      const ls = COL_LINES[c][state.lang === "zh" ? "zh" : "en"];
      svg += `<text x="${cx}" y="${mt - 25}" text-anchor="middle" font-size="10.8" font-weight="600" fill="#3c4043">${esc(ls[0])}</text>`;
      svg += `<text x="${cx}" y="${mt - 11}" text-anchor="middle" font-size="10.8" font-weight="600" fill="#3c4043">${esc(ls[1])}</text>`;
    });
    svg += `<text x="${W - mr / 2}" y="${mt - 14}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#5f6368">${esc(t("Total", "合计"))}</text>`;

    rows.forEach((r, ri) => {
      const y = mt + ri * ch;
      const rowColor = SUPPORT_META[r].color;
      svg += `<text x="${ml - 12}" y="${y + ch / 2 + 4}" text-anchor="end" font-size="11.5" font-weight="600" fill="#202124">${esc(t(SUPPORT_META[r].en, SUPPORT_META[r].zh))}</text>`;
      let rowSum = 0;
      cols.forEach((c, ci) => {
        const n = counts[`${r}|${c}`];
        rowSum += n;
        const x = ml + ci * cw + 3;
        const cx = x + (cw - 6) / 2;
        const cy = y + ch / 2;
        svg += `<rect class="${n > 0 ? "hm-cell" : ""}" data-r="${r}" data-c="${c}" x="${x}" y="${y + 3}" width="${cw - 6}" height="${ch - 6}" rx="7" fill="${n > 0 ? "#ffffff" : "#f8f9fa"}" stroke="#e8eaed" stroke-width="1"/>`;
        if (n > 0) {
          const rad = 9 + 10.5 * Math.sqrt(n / maxVal);
          svg += `<circle pointer-events="none" cx="${cx}" cy="${cy}" r="${rad.toFixed(1)}" fill="${rowColor}" fill-opacity="${(0.18 + 0.72 * (n / maxVal)).toFixed(2)}"/>`;
          svg += `<text pointer-events="none" x="${cx}" y="${cy + 4}" text-anchor="middle" font-size="12" font-weight="700" fill="${n / maxVal > 0.35 ? "#ffffff" : rowColor}">${n}</text>`;
        } else {
          svg += `<text pointer-events="none" x="${cx}" y="${cy + 4}" text-anchor="middle" font-size="12" fill="#bdc1c6">·</text>`;
        }
      });
      svg += `<text x="${W - mr / 2}" y="${y + ch / 2 + 4}" text-anchor="middle" font-size="12" font-weight="700" fill="#3c4043">${rowSum}</text>`;
    });

    svg += `</svg>`;
    const container = $("#matrix-chart");
    container.innerHTML = svg;

    $$("rect.hm-cell", container).forEach((cell) => {
      const r = cell.dataset.r;
      const c = cell.dataset.c;
      const matches = DATA.papers.filter((p) => p.support_bucket === r && p.modality_bucket === c);
      const preview = matches.slice(0, 6).map((p) => p.short_name).join(", ");
      const tipText = `${t(SUPPORT_META[r].en, SUPPORT_META[r].zh)} · ${t(MODALITY_META[c].en, MODALITY_META[c].zh)}: ${matches.length}\n${preview}${matches.length > 6 ? " …" : ""}\n${t("Click to filter papers below", "点击筛选下方论文")}`;
      cell.addEventListener("mousemove", (e) => showTip(e, tipText));
      cell.addEventListener("mouseleave", hideTip);
      cell.addEventListener("click", () => {
        resetAllFilters();
        state.support = r;
        state.modality = c;
        syncControlInputs();
        renderOrgsCloud();
        renderTimelineChart();
        renderExplorer();
        $("#explorer").scrollIntoView({ behavior: "smooth" });
      });
    });
  }

  /* ---------- FIG 3: Animated Objective Distribution Progress Bars ---------- */
  function renderObjectiveBars() {
    const counts = new Map();
    DATA.papers.forEach((p) => {
      (p.objective_tags || []).forEach((tg) => counts.set(tg, (counts.get(tg) || 0) + 1));
    });
    const sorted = Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
    const maxV = sorted.length ? sorted[0][1] : 1;
    const palette = ["#125c4b", "#1a73e8", "#6e3fa9", "#d18a30", "#b5473c", "#2a7b6f", "#4c6ef5", "#8a56ac"];

    const el = $("#objective-bars");
    el.innerHTML = sorted
      .slice(0, 9)
      .map(([tag, n], idx) => {
        const pct = Math.max(8, Math.round((n / maxV) * 100));
        const lbl = state.lang === "zh" ? (OBJ_ZH[tag] || tag) : tag;
        const col = palette[idx % palette.length];
        return `
          <button type="button" class="obj-bar-row" data-jump-obj="${esc(tag)}">
            <span class="obj-bar-label" title="${esc(lbl)}">${esc(lbl)}</span>
            <span class="obj-bar-track"><span class="obj-bar-fill" style="width:${pct}%;background:${col}"></span></span>
            <span class="obj-bar-num">${n}</span>
          </button>`;
      })
      .join("");

    $$("[data-jump-obj]", el).forEach((btn) => {
      btn.addEventListener("click", () => {
        resetAllFilters();
        state.objective = btn.dataset.jumpObj;
        syncControlInputs();
        renderOrgsCloud();
        renderExplorer();
        $("#explorer").scrollIntoView({ behavior: "smooth" });
      });
    });
  }

  /* ---------- Explorer Controls & Filtering ---------- */
  function populateSelects() {
    const orgSel = $("#filter-org");
    const orgGroups = getOrgGroups();
    orgSel.innerHTML =
      `<option value="all">${esc(t(`All ${orgGroups.length} institutions`, `全部 ${orgGroups.length} 家单位`))}</option>` +
      orgGroups.map((g) => `<option value="${esc(g.name)}">${esc(g.name)} · ${g.count}</option>`).join("");
    orgSel.value = state.orgGroup;

    const modSel = $("#filter-modality");
    modSel.innerHTML =
      `<option value="all">${esc(t("All tracks", "全部方向"))}</option>` +
      MODALITY_ORDER.map(
        (k) => `<option value="${k}">${esc(t(MODALITY_META[k].en, MODALITY_META[k].zh))}</option>`
      ).join("");
    modSel.value = state.modality;

    const supSel = $("#filter-support");
    supSel.innerHTML =
      `<option value="all">${esc(t("All supervision types", "全部监督方式"))}</option>` +
      SUPPORT_ORDER.map(
        (k) => `<option value="${k}">${esc(t(SUPPORT_META[k].en, SUPPORT_META[k].zh))}</option>`
      ).join("");
    supSel.value = state.support;

    const objSet = new Set();
    DATA.papers.forEach((p) => (p.objective_tags || []).forEach((tg) => objSet.add(tg)));
    const objList = Array.from(objSet).sort();
    const objSel = $("#filter-objective");
    objSel.innerHTML =
      `<option value="all">${esc(t("All objectives", "全部损失目标"))}</option>` +
      objList.map((tg) => `<option value="${esc(tg)}">${esc(state.lang === "zh" ? (OBJ_ZH[tg] || tg) : tg)}</option>`).join("");
    objSel.value = state.objective;

    const evSel = $("#filter-evidence");
    evSel.innerHTML = [
      ["all", t("All audit levels", "全部核验深度")],
      ["M", t("Full method checked", "原文方法已核验")],
      ["R", t("Abstract and code checked", "摘要与开源已核验")],
      ["P", t("Partial audit", "部分核验")],
      ["A", t("Abstract and org checked", "摘要与单位已核验")],
    ].map(([v, lbl]) => `<option value="${v}">${esc(lbl)}</option>`).join("");
    evSel.value = state.evidence;

    const sortSel = $("#filter-sort");
    sortSel.innerHTML = [
      ["featured", t("Sort: Featured", "排序：默认推荐")],
      ["newest", t("Sort: Newest first", "排序：最新优先")],
      ["oldest", t("Sort: Oldest first", "排序：最早优先")],
      ["name", t("Sort: Name A–Z", "排序：名称 A–Z")],
    ].map(([v, lbl]) => `<option value="${v}">${esc(lbl)}</option>`).join("");
    sortSel.value = state.sort;

    const cnt = (k) => DATA.papers.filter((p) => p.modality_bucket === k).length;
    const wbC = DATA.papers.filter((p) => p.worldbench_series).length;
    const tabLabels = {
      all: t(`All ${DATA.papers.length}`, `全部 ${DATA.papers.length}`),
      image_flow: t(`Image & Flow · ${cnt("image_flow")}`, `图像流匹配 · ${cnt("image_flow")}`),
      discrete_dlm: t(`Discrete dLLM · ${cnt("discrete_dlm")}`, `离散 dLLM · ${cnt("discrete_dlm")}`),
      video_mm: t(`Video & MM · ${cnt("video_mm")}`, `视频多模态 · ${cnt("video_mm")}`),
      robotics_3d_audio: t(`3D · VLA · Audio · ${cnt("robotics_3d_audio")}`, `3D · VLA · 语音 · ${cnt("robotics_3d_audio")}`),
      worldbench: t(`WorldBench · ${wbC}`, `WorldBench · ${wbC}`),
    };
    $$("#track-tabs button").forEach((b) => {
      if (tabLabels[b.dataset.track]) b.textContent = tabLabels[b.dataset.track];
    });
  }

  function syncControlInputs() {
    $$("#track-tabs button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.track === state.track)));
    $$("#view-toggle button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.view === state.view)));
    $("#filter-org").value = state.orgGroup;
    $("#filter-modality").value = state.modality;
    $("#filter-support").value = state.support;
    $("#filter-objective").value = state.objective;
    $("#filter-evidence").value = state.evidence;
    $("#filter-sort").value = state.sort;
    $("#filter-code").checked = state.codeOnly;
    $("#search-input").value = state.search;
    $("#search-clear").hidden = !state.search;
  }

  function getFilteredPapers() {
    const q = state.search.trim().toLowerCase();
    let list = DATA.papers.filter((p) => {
      if (state.track === "worldbench" && !p.worldbench_series) return false;
      if (state.track !== "all" && state.track !== "worldbench" && p.modality_bucket !== state.track) return false;
      if (state.stageFilterIds && !state.stageFilterIds.has(p.id)) return false;
      if (state.orgGroup !== "all" && p.org_group !== state.orgGroup) return false;
      if (state.modality !== "all" && p.modality_bucket !== state.modality) return false;
      if (state.support !== "all" && p.support_bucket !== state.support) return false;
      if (state.objective !== "all" && !(p.objective_tags || []).includes(state.objective)) return false;
      if (state.evidence !== "all" && p.evidence_label !== state.evidence) return false;
      if (state.era !== "all" && getEra(p.first_date) !== state.era) return false;
      if (state.codeOnly && !p.github_url) return false;
      if (q) {
        const hay = [
          p.short_name,
          p.title,
          (p.authors || []).join(" "),
          p.org || "",
          p.org_group || "",
          p.arxiv_id || "",
          p.venue_short || "",
          p.summary_note || "",
          p.state_source || "",
          p.teacher_signal_objective || "",
          (p.objective_tags || []).join(" "),
          p.subsection || "",
        ]
          .join(" ")
          .toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    if (state.sort === "newest") {
      list = [...list].sort((a, b) => (b.first_date || "").localeCompare(a.first_date || ""));
    } else if (state.sort === "oldest") {
      list = [...list].sort((a, b) => (a.first_date || "").localeCompare(b.first_date || ""));
    } else if (state.sort === "name") {
      list = [...list].sort((a, b) => a.short_name.localeCompare(b.short_name));
    }
    return list;
  }

  function formatAuthors(authors) {
    if (!authors || !authors.length) return "";
    if (authors.length <= 5) return authors.join(", ");
    return `${authors.slice(0, 4).join(", ")}, …, ${authors[authors.length - 1]}`;
  }

  function renderOrgPill(p) {
    if (!p.org) return "";
    const icon = p.org_logo
      ? `<img src="${logoSrc(p.org_logo)}" alt="${esc(p.org_group || p.org)}">`
      : "";
    return `<span class="org-pill">${icon}<span>${esc(p.org)}</span></span>`;
  }

  function renderActiveChips() {
    const chips = [];
    if (state.stageFilterIds) chips.push({ key: "stageFilterIds", label: state.stageFilterLabel || "OPD Stage" });
    if (state.orgGroup !== "all") chips.push({ key: "orgGroup", label: state.orgGroup });
    if (state.era !== "all") chips.push({ key: "era", label: `${t("Era", "时期")}: ${state.era}` });
    if (state.modality !== "all") chips.push({ key: "modality", label: t(MODALITY_META[state.modality].en, MODALITY_META[state.modality].zh) });
    if (state.support !== "all") chips.push({ key: "support", label: t(SUPPORT_META[state.support].en, SUPPORT_META[state.support].zh) });
    if (state.objective !== "all") chips.push({ key: "objective", label: state.lang === "zh" ? (OBJ_ZH[state.objective] || state.objective) : state.objective });
    if (state.evidence !== "all") chips.push({ key: "evidence", label: `[${state.evidence}]` });
    if (state.codeOnly) chips.push({ key: "codeOnly", label: t("Has code", "有开源代码") });

    const clearAllHtml =
      chips.length >= 2
        ? `<button type="button" class="active-chip" data-clear-all="1" style="background:#f1f3f4;color:#3c4043;cursor:pointer">${esc(t("Clear all ×", "清除全部 ×"))}</button>`
        : "";

    $("#active-filters").innerHTML =
      chips
        .map((c) => `<button type="button" class="active-chip" data-clear-chip="${c.key}" aria-label="Remove ${esc(c.label)}" style="cursor:pointer">${esc(c.label)} <span aria-hidden="true">×</span></button>`)
        .join("") + clearAllHtml;

    $$("[data-clear-chip]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.dataset.clearChip;
        if (k === "codeOnly") state.codeOnly = false;
        else if (k === "stageFilterIds") { state.stageFilterIds = null; state.stageFilterLabel = null; }
        else state[k] = "all";
        syncControlInputs();
        renderOrgsCloud();
        renderTimelineChart();
        renderExplorer();
      });
    });

    const clearAllBtn = $("[data-clear-all]");
    if (clearAllBtn) {
      clearAllBtn.addEventListener("click", () => {
        resetAllFilters();
        syncControlInputs();
        renderOrgsCloud();
        renderTimelineChart();
        renderExplorer();
      });
    }
  }

  function renderExplorer() {
    const items = getFilteredPapers();
    const LIMIT = 40;
    const truncated = !state.showAllExplorer && items.length > LIMIT;
    const shown = truncated ? items.slice(0, LIMIT) : items;

    $("#result-count").innerHTML = t(
      `Showing <strong>${shown.length}</strong> of <strong>${items.length}</strong> matching (${DATA.papers.length} total Diffusion OPD papers)`,
      `当前显示 <strong>${shown.length}</strong> / <strong>${items.length}</strong> 篇匹配论文（共收录 ${DATA.papers.length} 篇扩散 OPD）`
    );
    renderActiveChips();

    const out = $("#explorer-output");
    if (!items.length) {
      out.innerHTML = `<div class="empty-state">${esc(t("No papers match the current filters. Try clearing one filter or broadening your query.", "没有符合当前筛选条件的论文，请尝试重置筛选或更换关键词。"))}</div>`;
      return;
    }

    const showMoreHtml = truncated
      ? `<div class="show-more-bar">
           <span>${esc(t(`Showing top ${LIMIT} of ${items.length} matching Diffusion OPD papers.`, `已展示前 ${LIMIT} 篇（共 ${items.length} 篇匹配结果）。`))}</span>
           <button type="button" id="btn-show-all-explorer">${esc(t(`Show all ${items.length} papers ↓`, `展开全部 ${items.length} 篇论文 ↓`))}</button>
         </div>`
      : "";

    if (state.view === "table") {
      const grouped = state.sort === "featured";
      let lastSec = null;
      const rowsHtml = shown
        .map((p) => {
          let banner = "";
          if (grouped && p.section_id !== lastSec) {
            lastSec = p.section_id;
            const sObj = DATA.sections.find((s) => s.id === p.section_id);
            const col = SECTION_COLORS[p.section_id] || "#125c4b";
            banner = `<tr class="sec-banner"><td colspan="4" style="background:${col}">${esc(sObj ? t(sObj.title, sObj.title_zh) : p.section_id)}</td></tr>`;
          }
          const sup = SUPPORT_META[p.support_bucket] || SUPPORT_META.student_state;
          const mod = MODALITY_META[p.modality_bucket] || MODALITY_META.image_flow;
          return (
            banner +
            `<tr class="${p.worldbench_series ? "is-worldbench" : ""}">
              <td style="width:186px">
                <div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap">
                  <strong>${renderInlineMath(p.short_name)}</strong>
                  <span class="badge-ev badge-ev-${esc(p.evidence_label)}">[${esc(p.evidence_label)}]</span>
                </div>
                <div style="margin-top:4px">${renderOrgPill(p)}</div>
              </td>
              <td>
                <div style="font-weight:600;color:#202124;line-height:1.4">${renderInlineMath(p.title)}</div>
                <div style="display:flex;align-items:center;gap:6px;margin-top:4px;flex-wrap:wrap">
                  <span class="venue-pill ${venueClass(p.venue_short)}">${esc(p.venue_short || "")}</span>
                  <span style="font-size:11px;color:#5f6368">${esc(p.first_date || "")}</span>
                </div>
              </td>
              <td style="width:142px">
                <div class="stack-pills">
                  <span class="badge-meta badge-support-${esc(p.support_bucket)}">${esc(t(sup.en, sup.zh))}</span>
                  <span class="badge-meta">${esc(t(mod.en, mod.zh))}</span>
                </div>
              </td>
              <td style="width:152px">
                <div class="paper-actions">
                  ${p.paper_url ? `<a class="mini-btn arxiv" href="${esc(p.paper_url)}" target="_blank" rel="noopener"><svg aria-hidden="true"><use href="#icon-arxiv"></use></svg>${p.arxiv_id ? "arXiv" : "Paper"}</a>` : ""}
                  ${p.website_url ? `<a class="mini-btn" href="${esc(p.website_url)}" target="_blank" rel="noopener"><svg aria-hidden="true"><use href="#icon-globe"></use></svg>${esc(t("Site", "主页"))}</a>` : ""}
                  ${p.github_url ? `<a class="mini-btn code" href="${esc(p.github_url)}" target="_blank" rel="noopener"><svg aria-hidden="true"><use href="#icon-github"></use></svg>Code</a>` : ""}
                  <button type="button" class="mini-btn" data-bib-id="${esc(p.id)}">BibTeX</button>
                </div>
              </td>
            </tr>`
          );
        })
        .join("");

      out.innerHTML =
        `<div class="table-scroll" style="margin-top:0">
          <table class="matrix-table">
            <thead>
              <tr>
                <th>${esc(t("Method & Institution", "方法与研究单位"))}</th>
                <th>${esc(t("Title & Venue", "论文与发表"))}</th>
                <th>${esc(t("Support & Track", "支撑与领域"))}</th>
                <th>${esc(t("Links", "资源"))}</th>
              </tr>
            </thead>
            <tbody>${rowsHtml}</tbody>
          </table>
        </div>` + showMoreHtml;
    } else {
      out.innerHTML = `<div class="paper-list">${shown.map(renderPaperCard).join("")}</div>` + showMoreHtml;
    }

    const showMoreBtn = $("#btn-show-all-explorer", out);
    if (showMoreBtn) {
      showMoreBtn.addEventListener("click", () => {
        state.showAllExplorer = true;
        renderExplorer();
      });
    }

    $$("[data-bib-id]", out).forEach((btn) => {
      btn.addEventListener("click", () => openBibDialog(btn.dataset.bibId));
    });

    $$("[data-click-obj]", out).forEach((btn) => {
      btn.addEventListener("click", () => {
        const tg = btn.dataset.clickObj;
        state.objective = state.objective === tg ? "all" : tg;
        syncControlInputs();
        renderExplorer();
      });
    });

    $$("[data-show-in-graph]", out).forEach((btn) => {
      btn.addEventListener("click", () => jumpToPaperInGraph(btn.dataset.showInGraph));
    });

    $$("[data-toggle-audit]", out).forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.dataset.toggleAudit;
        const drawer = $(`#audit-${CSS.escape(id)}`, out);
        if (!drawer) return;
        const open = drawer.hidden;
        drawer.hidden = !open;
        btn.classList.toggle("active", open);
        btn.setAttribute("aria-expanded", String(open));
        if (open) state.expandedIds.add(id);
        else state.expandedIds.delete(id);
      });
    });
  }

  function renderPaperCard(p) {
    const sup = SUPPORT_META[p.support_bucket] || SUPPORT_META.student_state;
    const mod = MODALITY_META[p.modality_bucket] || MODALITY_META.image_flow;
    const isOpen = state.expandedIds.has(p.id);
    return `
      <div class="paper-card ${p.worldbench_series ? "is-worldbench" : ""}">
        <div class="paper-top">
          <div class="paper-ident">
            <span class="paper-short">${renderInlineMath(p.short_name)}</span>
            <span class="badge-ev badge-ev-${esc(p.evidence_label)}" title="${esc(p.verification || "")}">[${esc(p.evidence_label)}]</span>
            ${renderOrgPill(p)}
            <span class="badge-meta badge-support-${esc(p.support_bucket)}">${esc(t(sup.en, sup.zh))}</span>
            <span class="badge-meta">${esc(t(mod.en, mod.zh))}</span>
          </div>
          <span class="paper-date-wrap">
            <span class="venue-pill ${venueClass(p.venue_short)}">${esc(p.venue_short || "")}</span>
            <span class="paper-date">${esc(p.first_date || "")}</span>
          </span>
        </div>
        <div class="paper-title">${renderInlineMath(p.title)}</div>
        <div class="paper-authors">${esc(formatAuthors(p.authors))}</div>
        <p class="paper-summary">${renderInlineMath(p.summary_note)}</p>
        <div class="paper-footer">
          <div class="tag-list">
            ${(p.objective_tags || [])
              .map((tg) => `<button type="button" class="obj-tag" data-click-obj="${esc(tg)}">${esc(state.lang === "zh" ? (OBJ_ZH[tg] || tg) : tg)}</button>`)
              .join("")}
          </div>
          <div class="paper-actions">
            ${p.paper_url ? `<a class="mini-btn arxiv" href="${esc(p.paper_url)}" target="_blank" rel="noopener"><svg aria-hidden="true"><use href="#icon-arxiv"></use></svg>${p.arxiv_id ? `arXiv:${esc(p.arxiv_id)}` : esc(t("Paper", "论文"))}</a>` : ""}
            ${p.website_url ? `<a class="mini-btn" href="${esc(p.website_url)}" target="_blank" rel="noopener"><svg aria-hidden="true"><use href="#icon-globe"></use></svg>${esc(t("Website", "主页"))}</a>` : ""}
            ${p.github_url ? `<a class="mini-btn code" href="${esc(p.github_url)}" target="_blank" rel="noopener"><svg aria-hidden="true"><use href="#icon-github"></use></svg>GitHub</a>` : ""}
            <button type="button" class="mini-btn" data-show-in-graph="${esc(p.id)}">${esc(t("Lineage ↑", "范式图 ↑"))}</button>
            <button type="button" class="mini-btn ${isOpen ? "active" : ""}" data-toggle-audit="${esc(p.id)}" aria-expanded="${isOpen}">${esc(t("Audit ▾", "详情 ▾"))}</button>
            <button type="button" class="mini-btn" data-bib-id="${esc(p.id)}">BibTeX</button>
          </div>
        </div>
        <div class="audit-drawer" id="audit-${esc(p.id)}" ${isOpen ? "" : "hidden"}>
          <div class="audit-field">
            <b>${esc(t("Student State / Rollout Source", "学生状态 / 轨迹来源"))}</b>
            <span>${renderInlineMath(p.state_source || "—")}</span>
          </div>
          <div class="audit-field">
            <b>${esc(t("Teacher Interface & Objective", "教师接口与监督目标"))}</b>
            <span>${renderInlineMath(p.teacher_signal_objective || "—")}</span>
          </div>
          <div class="audit-field">
            <b>${esc(t("Backbone / Domain Scope", "模型骨干与任务范围"))}</b>
            <span>${renderInlineMath(p.model_modality || "—")}</span>
          </div>
          <div class="audit-field">
            <b>${esc(t("Institution & Verification Date", "研究单位与核验日期"))}</b>
            <span>${esc(p.org || "—")} · ${esc(p.checked_date || DATA.last_updated)}</span>
          </div>
          ${p.limitations ? `<div class="audit-field full"><b>${esc(t("Caveats / Limitations", "核验备注与局限"))}</b><span>${renderInlineMath(p.limitations)}</span></div>` : ""}
        </div>
      </div>
    `;
  }

  /* ---------- Interactive Diffusion OPD Playbook ---------- */
  function computePlaybook() {
    const { domain, teacher, budget, reward } = state.pb;

    if (domain === "video") {
      if (teacher === "self") {
        return {
          title_en: "OPSD-V, DECODE & CodecOPSD for drift · PhysOPSD, LIFT & HPSD for privileged context",
          title_zh: "抗漂移选 OPSD-V、DECODE、CodecOPSD · 特权自蒸馏选 PhysOPSD、LIFT、HPSD",
          desc_en:
            "Roll out the autoregressive video student on its own drifted history and query a clean-history or privileged physics, layout, or first-frame self-teacher for dense corrective supervision.",
          desc_zh:
            "让自回归视频学生在自己已经产生漂移的历史帧上继续展开，再用干净历史基底或带物理代码、未来布局、高质量首帧的特权自教师提供逐帧纠偏。",
          methods: ["OPSD-V", "DECODE", "PhysOPSD", "LIFT", "HPSD", "CodecOPSD"],
          guardrail_en:
            "Keep unpredictable new content separate from accumulated drift as in DECODE, and guard against first-frame condition mismatch as in HPSD.",
          guardrail_zh:
            "把正常的新内容变化和累积漂移拆开处理，同时防范首帧条件和学生实际内容对不上的错配问题。",
        };
      }
      return {
        title_en: budget === "time" ? "AnyFlow, AnyFlow 2.0 & StepBridge" : "History Forcing, Compress to Remember, OmniOPD & IRIS-OPD",
        title_zh: budget === "time" ? "提速优先选 AnyFlow、AnyFlow 2.0 与 StepBridge" : "长时程与多模态选 History Forcing、Compress to Remember、OmniOPD 与 IRIS-OPD",
        desc_en:
          "Supervise flow-map jumps and proxy trajectories on student states with AnyFlow 2.0 and StepBridge, strengthen long-horizon memory with History Forcing and Compress to Remember, or unify audio-video and multimodal experts with OmniOPD, IRIS-OPD, and MultiLive.",
        desc_zh:
          "想加速看流图与两步代理轨迹 AnyFlow 2.0 和 StepBridge；看重长时程一致性选 History Forcing 与 Compress to Remember；要融合音视频或多模态专家选 OmniOPD、IRIS-OPD 与 MultiLive。",
        methods: ["AnyFlow", "AnyFlow 2.0", "History Forcing", "StepBridge", "OmniOPD", "IRIS-OPD"],
        guardrail_en:
          "Decouple cross-modal conditioning drift in joint audio-video distillation as in OmniOPD, or use prompt-paired adversarial flow feedback for black-box teachers as in OP-AFD.",
        guardrail_zh:
          "做联合音视频或多视角蒸馏时要解耦跨模态条件漂移，遇到黑盒视频教师可以改用 OP-AFD 的前向流匹配反馈。",
      };
    }

    if (domain === "dlm") {
      if (teacher === "self") {
        return {
          title_en: "d-OPSD, dOPSD, TSD & COPSD",
          title_zh: "未来状态自蒸馏选 d-OPSD、dOPSD、TSD 与 COPSD",
          desc_en:
            "Query the same masked diffusion language model at later, less-masked decoding steps and use those sharper predictions to supervise earlier high-mask steps via reverse KL or generalized JSD.",
          desc_zh:
            "拿同一个离散扩散语言模型在更晚解码步、掩码更少时的分布当老师，去教更早高掩码阶段的自己。",
          methods: ["d-OPSD", "dOPSD", "TSD", "COPSD"],
          guardrail_en:
            "Calibrate early-stage probabilities as in COPSD and weight by verifier or length as in TSD so aggressive parallel unmasking stays coherent.",
          guardrail_zh:
            "注意做好早期步概率校准并结合长度或验证加权，防止并行解掩码步子迈太大导致语句断裂。",
        };
      }
      return {
        title_en: teacher === "single" ? "d-OPD, CrossDLM, OPDLM & Nemotron-Diff-Uni" : "TOPD, HOPD, Rethinking DLM KD & Outcome-Routed DLM",
        title_zh: teacher === "single" ? "从自回归模型迁移选 d-OPD、CrossDLM、OPDLM 与 Nemotron-Diff-Uni" : "按轨迹与犹豫度分配信用选 TOPD、HOPD 与 Rethinking DLM KD",
        desc_en:
          "Supervise the masked decoding traces the student actually visits. Bridge left-to-right AR teachers to bidirectional diffusion students with CrossDLM, d-OPD, or ForkLeft, and stabilize training with a trust-region anchor.",
        desc_zh:
          "直接在学生真正走到的掩码轨迹上加 KL 监督。从自回归模型往扩散语言模型迁移时，用 CrossDLM、d-OPD 或 ForkLeft 解决单向与双向错配，再加信赖域锚定稳住更新。",
        methods: ["d-OPD", "CrossDLM", "OPDLM", "ForkLeft", "TOPD", "HOPD", "Rethinking DLM KD"],
        guardrail_en:
          "Plain forward KL on static teacher text can score worse than standard denoising — warm up offline first, then switch to confidence-weighted on-policy trajectory loss.",
        guardrail_zh:
          "静态教师语料上的普通前向 KL 甚至可能不如原版去噪损失，最好先离线预热再切到置信度加权的 on-policy 轨迹蒸馏。",
      };
    }

    if (domain === "vla") {
      if (teacher === "self") {
        return {
          title_en: "HINT-WAM, DelayOPSD, WAM-Policy & DistillCast",
          title_zh: "特权信息自蒸馏选 HINT-WAM、DelayOPSD、WAM-Policy 与 DistillCast",
          desc_en:
            "Feed training-only privileged signals — future demonstration video, zero-latency synchronous states, or future radar — to a self-teacher on the student's own denoising rollouts without needing simulator rewards.",
          desc_zh:
            "把训练期能拿到的未来示范视频、零延迟同步帧或未来雷达喂给同源特权自教师，直接在学生去噪轨迹上纠偏，不用依赖仿真奖励。",
          methods: ["HINT-WAM", "DelayOPSD", "WAM-Policy", "DistillCast", "TRACE-GS", "AMBIT"],
          guardrail_en:
            "For multimodal robot actions, match the action distribution with an energy score or velocity field instead of regressing a single averaged action.",
          guardrail_zh:
            "面对多峰连续动作分布，用能量分数或速度场过程监督比直接回归单个动作稳得多，不容易出现均值塌缩。",
        };
      }
      return {
        title_en: reward === "yes" ? "ReOPD & Two-Stage Embodied" : "VLA-MOPD, RoboMOPD, Flow3D-OPD, PAD & AudioMixdown",
        title_zh: reward === "yes" ? "OPD 结合环境 RL 超越老师选 ReOPD 与 Two-Stage Embodied" : "多专家汇总选 VLA-MOPD、RoboMOPD、Flow3D-OPD、PAD 与 AudioMixdown",
        desc_en:
          "Supervise the action velocity field along closed-loop student rollouts rather than only final action chunks. Use PAD for black-box heterogeneous teachers, FastOPD or DriftOPD for lightweight deployment, and Flow3D-OPD or AudioMixdown for 3D and audio.",
        desc_zh:
          "在闭环展开状态上监督动作速度场过程，而不是只模仿最终动作结果；教师是黑盒或归一化不同时选 PAD，追求轻量部署选 FastOPD 或 DriftOPD，3D 和音频专家合体选 Flow3D-OPD 与 AudioMixdown。",
        methods: ["VLA-MOPD", "RoboMOPD", "ReOPD", "PAD", "FastOPD", "Flow3D-OPD", "AudioMixdown"],
        guardrail_en:
          "Verify that teacher and student share identical action normalization before white-box velocity distillation; otherwise switch to black-box physical-action distillation with PAD.",
        guardrail_zh:
          "做白盒速度场蒸馏前先确认师生动作归一化完全一致；如果教师异构或归一化不同，直接走黑盒物理动作蒸馏 PAD。",
      };
    }

    // Default: image_flow
    if (teacher === "self") {
      return {
        title_en: "DiffusionOPSD & R-OPSD · D-OPSD, MT-OPSD & Hindsight Twins · FlowErase-OPD",
        title_zh: "奖励自蒸馏选 DiffusionOPSD 与 R-OPSD · 特权自蒸馏选 D-OPSD、MT-OPSD · 擦除选 FlowErase-OPD",
        desc_en:
          "Without external specialists, build realizable reward-guided targets with DiffusionOPSD, R-OPSD, or Self-OPD, feed privileged context or rewritten prompts to a self-teacher with D-OPSD, PE-OPSD, MT-OPSD, or Hindsight Twins, or erase concepts safely with anchored student-state OPD.",
        desc_zh:
          "没有外部专家时，可以用 DiffusionOPSD、R-OPSD 或 Self-OPD 靠奖励自构造目标，也可以用 D-OPSD、PE-OPSD、MT-OPSD 和 Hindsight Twins 把特权提示或干净历史内化进学生，概念擦除则看 FlowErase-OPD 与 OPSD-Erase。",
        methods: ["DiffusionOPSD", "R-OPSD", "D-OPSD", "MT-OPSD", "Hindsight Twins", "FlowErase-OPD", "OPSD-Erase"],
        guardrail_en:
          "Unbounded Euclidean reward steps can cause 16px lattice reward hacking — enforce realizable targets as in R-OPSD and anchor benign prompts during concept erasure.",
        guardrail_zh:
          "无约束的欧氏奖励步容易诱发 16px 网格伪影劫持，记得像 R-OPSD 一样限制目标可实现性，做概念擦除时在正常提示上加锚定保护。",
      };
    }

    if (teacher === "single" && budget !== "edit") {
      return {
        title_en: "DexOPD, CARE-OPD & STEP-OPD · Poly-OPD & Any-OPD",
        title_zh: "目标外推超越教师选 DexOPD、CARE-OPD、STEP-OPD · 跨潜空间选 Poly-OPD 与 Any-OPD",
        desc_en:
          "Go beyond pure imitation with calibrated or dual target extrapolation in PrefixOPD, DexOPD, CARE-OPD, and DreOPD, fold CFG cleanly with PDM and GFD-OPD, or bridge different VAEs with Poly-OPD and Any-OPD.",
        desc_zh:
          "同潜空间下用温和或奖励校准的目标外推就能超过老师上限，代表是 PrefixOPD、DexOPD、CARE-OPD 与 DreOPD；师生 VAE 不同时，用 Poly-OPD 或 Any-OPD 做像素与表征桥接。",
        methods: ["DexOPD", "CARE-OPD", "STEP-OPD", "DreOPD", "GFD-OPD", "Poly-OPD", "Any-OPD"],
        guardrail_en:
          "Keep extrapolation mild or reward-calibrated — around $\\alpha = 0.25$ in PrefixOPD or calibrated in CARE-OPD — so aggressive steps do not push images off-manifold.",
        guardrail_zh:
          "外推幅度一定要温和或经过奖励校准，像 PrefixOPD 取 25% 外推或采用 CARE-OPD，步子太大会把生成推离正常图像分布。",
      };
    }

    return {
      title_en: budget === "data" ? "PrefixOPD, DiffusionOPD & Lens-MoRE" : "PrefixOPD, DanceOPD & CollectionLoRA",
      title_zh: budget === "data" ? "等数据优先选 PrefixOPD、DiffusionOPD 与 Lens-MoRE" : "等算力与高效多专家整合选 PrefixOPD、DanceOPD 与 CollectionLoRA",
      desc_en:
        "Put text-to-image queries at late low-noise steps where shifted steps are 5.75 times wider, and put editing queries at step 1 where 80.2% of the edit direction locks in. Stopping editing rollouts right after step 1 skips 81.8% of editing forwards, cutting total training time by 44.5% while raising the three-route editing suite by 15.5%.",
      desc_zh:
        "文生图查晚期低噪声步、利用 5.75 倍的步长放大，图像编辑直接查第 1 步、踩在 80.2% 编辑方向定型处；查完直接截断跳过 81.8% 的编辑前向，总训练省时 44.5%，三路线编辑均分还高 15.5%。",
      methods: ["PrefixOPD", "DanceOPD", "DiffusionOPD", "CollectionLoRA", "Lens-MoRE", "CapField-OPD"],
      guardrail_en:
        "Budget flips rankings on 32.7% of routes, and narrow single-route RL teachers hurt held-out editing in all 12 pairs by up to 42.5%. Screen every teacher for both target gain and non-target retention.",
      guardrail_zh:
        "等时间与等数据会让 32.7% 的路线排名翻盘，缺少跨路线正则的单任务 RL 教师在全部 12 组对比里都伤了未见编辑能力，最多掉分 42.5%，蒸馏前一定先做双项教师体检。",
    };
  }

  function renderPlaybook() {
    const rec = computePlaybook();
    $("#playbook-result").innerHTML = `
      <h3 style="margin-top:0">${renderInlineMath(t(rec.title_en, rec.title_zh))}</h3>
      <p>${renderInlineMath(t(rec.desc_en, rec.desc_zh))}</p>
      <div style="font-size:12px;font-weight:600;color:#5f6368">${esc(t("Recommended papers — click any to filter below", "推荐论文，点击即可在下方定位"))}</div>
      <div class="pb-methods">
        ${rec.methods
          .map((m) => `<button type="button" class="pb-method-chip" data-pb-jump="${esc(plainMath(m))}">${renderInlineMath(m)}</button>`)
          .join("")}
      </div>
      <div class="pb-guardrail">
        <strong>${esc(t("Watch out: ", "避坑提醒："))}</strong>${renderInlineMath(t(rec.guardrail_en, rec.guardrail_zh))}
      </div>
    `;

    $$("[data-pb-jump]").forEach((btn) => {
      btn.addEventListener("click", () => {
        resetAllFilters();
        state.search = btn.dataset.pbJump.split(" (")[0];
        syncControlInputs();
        renderOrgsCloud();
        renderExplorer();
        $("#explorer").scrollIntoView({ behavior: "smooth" });
      });
    });
  }

  /* ---------- Surveys / Candidates / Foundations Tabs ---------- */
  function renderRefTable() {
    const wrap = $("#ref-table-wrap");
    if (state.refTab === "surveys") {
      const entries = (DATA.related_surveys && DATA.related_surveys.entries) || [];
      const catZh = {
        diffusion_distillation: "扩散蒸馏",
        opd_llm: "LLM OPD",
        diffusion_language: "扩散 LM 与多模态",
        efficiency_background: "高效扩散与压缩",
      };
      const catEn = {
        diffusion_distillation: "Diffusion Distillation",
        opd_llm: "LLM OPD",
        diffusion_language: "Diffusion LM & MM",
        efficiency_background: "Efficiency",
      };
      wrap.innerHTML = `<div class="survey-cards-grid">${entries
        .map(
          (s) => `
        <div class="survey-card">
          <div class="survey-card-top">
            <span class="badge-meta">${esc(t(catEn[s.category] || s.category, catZh[s.category] || s.category))}</span>
            <span class="paper-date">${esc(s.checked_version || "")} · ${esc(s.version_date || "")}</span>
          </div>
          <h4><a href="${esc(s.url)}" target="_blank" rel="noopener">${esc(s.title)} ↗</a></h4>
          <p>${esc(s.relevance_and_limits || "")}</p>
        </div>`
        )
        .join("")}</div>`;
    } else if (state.refTab === "candidates") {
      const cands = DATA.additional_candidates || [];
      wrap.innerHTML = `<div class="table-scroll"><table class="matrix-table">
        <thead>
          <tr>
            <th>${esc(t("Candidate Lead", "待核验线索"))}</th>
            <th>${esc(t("Provisional Class", "暂定分类"))}</th>
            <th>${esc(t("Follow-up Audit Needed", "待核验事项"))}</th>
          </tr>
        </thead>
        <tbody>
          ${cands
            .map(
              (c) => `
            <tr>
              <td><a href="${esc(c.url)}" target="_blank" rel="noopener" style="font-weight:600;color:#0b57d0">${esc(c.title || c.id)} ↗</a></td>
              <td><span class="badge-meta">${esc(c.provisional_class || "candidate")}</span></td>
              <td>${esc(c.remaining || "")}</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table></div>`;
    } else {
      const founds = DATA.foundations || [];
      wrap.innerHTML = `<div class="table-scroll"><table class="matrix-table">
        <thead>
          <tr>
            <th>${esc(t("Topic", "主题"))}</th>
            <th>${esc(t("Reference", "代表文献"))}</th>
            <th>${esc(t("Boundary Distinction", "与扩散 OPD 的边界区分"))}</th>
          </tr>
        </thead>
        <tbody>
          ${founds
            .map((f) => {
              const linksHtml = esc(f.reference_md).replace(
                /\[([^\]]+)\]\((https?:\/\/[^)]+)\)/g,
                '<a href="$2" target="_blank" rel="noopener" style="color:#0b57d0;font-weight:600">$1 ↗</a>'
              );
              return `
              <tr>
                <td style="font-weight:600;white-space:nowrap">${esc(f.topic)}</td>
                <td>${linksHtml}</td>
                <td>${esc(f.relationship)}</td>
              </tr>`;
            })
            .join("")}
        </tbody>
      </table></div>`;
    }
  }

  /* ---------- Axes & Open Questions ---------- */
  function renderAxesAndQuestions() {
    $("#axes-table-wrap").innerHTML = `
      <table class="matrix-table">
        <thead>
          <tr>
            <th>${esc(t("Audit Axis", "审读维度"))}</th>
            <th>${esc(t("Key Diagnostic Questions", "核心核验问题"))}</th>
          </tr>
        </thead>
        <tbody>
          ${(DATA.comparison_axes || [])
            .map(
              (ax) => `
            <tr>
              <td style="font-weight:700;white-space:nowrap;color:#125c4b">${esc(t(ax.axis, ax.axis_zh))}</td>
              <td>${esc(t(ax.question, ax.question_zh))}</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>
    `;

    $("#open-questions-list").innerHTML = (DATA.open_questions || [])
      .map(
        (q, i) => `
      <li>
        <span class="q-num">Q${i + 1}</span>
        <span>${esc(t(q.en, q.zh))}</span>
      </li>`
      )
      .join("");
  }

  /* ---------- BibTeX Modal ---------- */
  const bibDialog = $("#bib-dialog");
  const bibCode = $("#bib-dialog-code");
  const bibTitle = $("#bib-dialog-title");
  const bibCopyBtn = $("#bib-copy-btn");

  function openBibDialog(paperId) {
    const p = byId.get(paperId);
    if (!p || !bibDialog) return;
    bibTitle.textContent = `${p.short_name} · BibTeX`;
    bibCode.textContent = p.bibtex || "";
    bibCopyBtn.classList.remove("copied");
    bibCopyBtn.textContent = t("Copy BibTeX", "复制 BibTeX");
    bibDialog.showModal();
  }

  async function copyText(text, btn, defaultLabel) {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    btn.classList.add("copied");
    btn.textContent = t("Copied!", "已复制");
    setTimeout(() => {
      btn.classList.remove("copied");
      btn.textContent = defaultLabel;
    }, 1500);
  }

  function resetAllFilters() {
    state.track = "all";
    state.search = "";
    state.stageFilterIds = null;
    state.stageFilterLabel = null;
    state.orgGroup = "all";
    state.modality = "all";
    state.support = "all";
    state.objective = "all";
    state.evidence = "all";
    state.era = "all";
    state.sort = "featured";
    state.codeOnly = false;
    state.showAllExplorer = false;
  }

  /* ---------- Scroll Progress, Scroll-Spy TOC, Back-to-Top & Dropdown ---------- */
  function initNavigation() {
    const toggle = $("#more-research-toggle");
    const menu = $("#more-research-links");
    if (toggle && menu) {
      toggle.addEventListener("click", (e) => {
        e.stopPropagation();
        const open = menu.hidden;
        menu.hidden = !open;
        toggle.setAttribute("aria-expanded", String(open));
      });
      document.addEventListener("click", () => {
        if (!menu.hidden) {
          menu.hidden = true;
          toggle.setAttribute("aria-expanded", "false");
        }
      });
    }

    const progressEl = $("#scroll-progress");
    const toTopBtn = $("#back-to-top");
    const tocLinks = $$(".contents a");
    const sections = tocLinks
      .map((a) => ({ link: a, el: $(a.getAttribute("href")) }))
      .filter((x) => x.el);

    if (toTopBtn) {
      toTopBtn.addEventListener("click", () => window.scrollTo({ top: 0, behavior: "smooth" }));
    }

    let ticking = false;
    const onScroll = () => {
      ticking = false;
      const scrollY = window.scrollY;
      const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      if (progressEl) progressEl.style.width = Math.min(100, (scrollY / maxScroll) * 100).toFixed(2) + "%";
      if (toTopBtn) toTopBtn.classList.toggle("show", scrollY > 480);

      if (sections.length) {
        const offset = 130;
        let current = sections[0];
        for (const s of sections) {
          if (s.el.getBoundingClientRect().top <= offset) current = s;
        }
        if (window.innerHeight + scrollY >= document.documentElement.scrollHeight - 24) {
          current = sections[sections.length - 1];
        }
        tocLinks.forEach((a) => a.classList.remove("active"));
        if (current) current.link.classList.add("active");
      }
    };

    window.addEventListener(
      "scroll",
      () => {
        if (!ticking) {
          ticking = true;
          requestAnimationFrame(onScroll);
        }
      },
      { passive: true }
    );
    onScroll();
  }

  /* ---------- Event Wiring ---------- */
  function bindEvents() {
    $$(".language-toggle button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.lang = btn.dataset.language;
        applyLanguage();
      });
    });

    $$("#paradigm-lens-tabs button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.paradigmLens = btn.dataset.plens;
        $$("#paradigm-lens-tabs button").forEach((b) =>
          b.setAttribute("aria-pressed", String(b.dataset.plens === state.paradigmLens))
        );
        renderParadigmBlueprint();
        renderParadigmDetail();
      });
    });

    $$("#lineage-focus-tabs button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.lineageFocus = btn.dataset.lfocus;
        $$("#lineage-focus-tabs button").forEach((b) =>
          b.setAttribute("aria-pressed", String(b.dataset.lfocus === state.lineageFocus))
        );
        renderLineageGraph("#lineage-canvas-wrap");
      });
    });

    const jumpInp = $("#lineage-jump-input");
    if (jumpInp) {
      jumpInp.addEventListener("change", () => {
        const val = jumpInp.value.trim().toLowerCase();
        if (!val) return;
        const found = DATA.papers.find(
          (p) =>
            `${plainMath(p.short_name)} (${p.arxiv_id || p.id})`.toLowerCase() === val ||
            plainMath(p.short_name).toLowerCase() === val ||
            (p.arxiv_id && p.arxiv_id === val) ||
            plainMath(p.short_name).toLowerCase().includes(val)
        );
        if (found) {
          jumpToPaperInGraph(found.id);
          jumpInp.value = "";
        }
      });
    }

    $("#toggle-bridges").addEventListener("change", (e) => {
      state.showBridges = e.target.checked;
      renderLineageGraph("#lineage-canvas-wrap");
    });

    const atlasDialog = $("#atlas-dialog");
    const atlasBody = $("#atlas-dialog-body");
    $("#open-atlas-fullscreen").addEventListener("click", () => {
      atlasBody.innerHTML = buildLineageSvgHtml();
      bindLineageEvents(atlasBody);
      atlasDialog.showModal();
    });
    $("#atlas-close-btn").addEventListener("click", () => atlasDialog.close());
    atlasDialog.addEventListener("click", (e) => {
      if (e.target === atlasDialog) atlasDialog.close();
    });
    $("#atlas-zoom-100").addEventListener("click", () => {
      const s = $("svg", atlasBody);
      if (s) s.style.width = "100%";
    });
    $("#atlas-zoom-130").addEventListener("click", () => {
      const s = $("svg", atlasBody);
      if (s) s.style.width = "135%";
    });
    const z170 = $("#atlas-zoom-170");
    if (z170) {
      z170.addEventListener("click", () => {
        const s = $("svg", atlasBody);
        if (s) s.style.width = "170%";
      });
    }

    $$("#timeline-mode button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.timelineGroup = btn.dataset.group;
        $$("#timeline-mode button").forEach((b) =>
          b.setAttribute("aria-pressed", String(b.dataset.group === state.timelineGroup))
        );
        renderTimelineChart();
      });
    });

    $$("#track-tabs button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.track = btn.dataset.track;
        state.showAllExplorer = false;
        syncControlInputs();
        renderExplorer();
      });
    });

    $$("#view-toggle button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.view = btn.dataset.view;
        syncControlInputs();
        renderExplorer();
      });
    });

    const searchInp = $("#search-input");
    searchInp.addEventListener("input", () => {
      state.search = searchInp.value;
      state.showAllExplorer = false;
      $("#search-clear").hidden = !state.search;
      renderExplorer();
    });
    $("#search-clear").addEventListener("click", () => {
      state.search = "";
      syncControlInputs();
      renderExplorer();
      searchInp.focus();
    });

    $("#filter-org").addEventListener("change", (e) => {
      state.orgGroup = e.target.value;
      state.showAllExplorer = false;
      renderOrgsCloud();
      renderExplorer();
    });
    $("#filter-modality").addEventListener("change", (e) => {
      state.modality = e.target.value;
      state.showAllExplorer = false;
      renderExplorer();
    });
    $("#filter-support").addEventListener("change", (e) => {
      state.support = e.target.value;
      state.showAllExplorer = false;
      renderExplorer();
    });
    $("#filter-objective").addEventListener("change", (e) => {
      state.objective = e.target.value;
      state.showAllExplorer = false;
      renderExplorer();
    });
    $("#filter-evidence").addEventListener("change", (e) => {
      state.evidence = e.target.value;
      state.showAllExplorer = false;
      renderExplorer();
    });
    $("#filter-sort").addEventListener("change", (e) => {
      state.sort = e.target.value;
      renderExplorer();
    });
    $("#filter-code").addEventListener("change", (e) => {
      state.codeOnly = e.target.checked;
      state.showAllExplorer = false;
      renderExplorer();
    });

    $("#reset-filters").addEventListener("click", () => {
      resetAllFilters();
      syncControlInputs();
      renderOrgsCloud();
      renderTimelineChart();
      renderExplorer();
    });

    $$("#playbook-controls [data-pb]").forEach((group) => {
      const key = group.dataset.pb;
      $$("button", group).forEach((btn) => {
        btn.addEventListener("click", () => {
          state.pb[key] = btn.dataset.val;
          $$("button", group).forEach((b) =>
            b.setAttribute("aria-pressed", String(b.dataset.val === state.pb[key]))
          );
          renderPlaybook();
        });
      });
    });

    $$("#ref-tabs button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.refTab = btn.dataset.ref;
        $$("#ref-tabs button").forEach((b) =>
          b.setAttribute("aria-pressed", String(b.dataset.ref === state.refTab))
        );
        renderRefTable();
      });
    });

    $("#bib-close-btn").addEventListener("click", () => bibDialog.close());
    bibDialog.addEventListener("click", (e) => {
      if (e.target === bibDialog) bibDialog.close();
    });
    bibCopyBtn.addEventListener("click", () =>
      copyText(bibCode.textContent, bibCopyBtn, t("Copy BibTeX", "复制 BibTeX"))
    );

    const copySync = $("#copy-sync-cmd");
    if (copySync) {
      copySync.addEventListener("click", () =>
        copyText($("#sync-cmd-pre").textContent, copySync, t("Copy", "复制命令"))
      );
    }
  }

  /* ---------- Boot ---------- */
  initI18nSnapshots();
  bindEvents();
  initNavigation();
  applyLanguage();
})();
