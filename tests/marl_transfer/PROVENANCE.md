# 来源与实现边界

这是交通控制移植实验，不是六篇论文原基准结果的复现。代码按论文和公开实现核对学习机制，
使用当前PyTorch实现独立Learner，保留SUMO基础设施；未安装原项目的SMAC/GRF/Overcooked。

| 名称 | 论文 | 公开代码/本地参考 |
|---|---|---|
| DDFG | Dynamic Deep Factor Graph for Multi-Agent Reinforcement Learning; TPAMI2026，早期预印本2024 | https://github.com/SICC-Group/DDFG ; https://arxiv.org/abs/2405.05542 |
| SPECTra | Scalable Multi-Agent Reinforcement Learning With Permutation-Free Networks; IEEEAccess2026 | https://github.com/funny-rl/SPECTra ; `参考代码/新训练框架/SPECTra-main` |
| S2Q | Retaining Suboptimal Actions to Follow Shifting Optima in Multi-Agent Reinforcement Learning; ICLR2026 | https://github.com/hyeon1996/S2Q ; `参考代码/新训练框架/S2Q-main` |
| DMCG | Deep Meta Coordination Graphs for Multi-agent Reinforcement Learning; 2025预印本，2026更新 | https://github.com/Nikunj-Gupta/dmcg-marl ; https://arxiv.org/abs/2502.04028 |
| ACAC | Agent-Centric Actor-Critic for Asynchronous Multi-Agent Reinforcement Learning; ICML2025 | https://github.com/LGAI-Research/acac ; https://proceedings.mlr.press/v267/jung25a.html |
| TRAMA | Trajectory-Class-Aware Multi-Agent Reinforcement Learning; ICLR2025 | https://github.com/aailab-kaist/TRAMA ; `参考代码/新训练框架/TRAMA-master` |

本地参考主要路径：SPECTra的`modules/agents/ss_rnn_agent.py`、`modules/mixers/ss_mixer.py`、
`learners/nq_learner.py`；S2Q的`s2q_smac/src/learners/sq_learner.py`与controller/actionselector；
TRAMA的`TRAMA_release_pymarl/src/learners/lagma_learner_gc.py`、VQ/cluster/goal agent；
DDFG的`offpolicy/algorithms/r_ddfg_cent_rw`；DMCG的`src/controllers/dmcg_controller.py`与
`modules/agents/gcn_lib.py`；ACAC的`acac/acac_marl/cores/acac`。

## 六个适配版本的具体取舍

- **DDFG**：保留独立图策略与联合价值TD；候选图改成每路口一个off/pair/triple类别槽，
  最多4个物理邻居，替代原无约束生成方式；图策略用有界标准化联合TD优势，
  不冒用原因子级GAE推导。动作探索与图选择均入日志，图更新使用实际采样图与旧logp。
- **SPECTra**：原own/ally/enemy实体拆分改成Movement实体与相位集合描述，保留单查询实体读取、
  GRU、集合注意力/注意力池化超网络、正权重两层Mixer和TD(lambda)。超网络尺寸与游戏动作头
  不原样复制；新增明确Padding Mask，不能声称解决单调性限制。
- **S2Q**：保留三组单调价值系统、中央非单调Q、共同候选选择与半数Q0轨迹；
  恢复论文一般形式的正下界抑制，并额外设置数值上界。当前用一步TD而非原TD(lambda)，
  中央Q和重构目标使用交通全局状态；默认执行期Q0不依赖全局状态。
- **DMCG**：保留关系通道组合、图表征、成对价值及max-sum；关系改为物理上下游。
  成对收益采用有符号低秩CP头与对称化；完整成对价值图和有限迭代推理不保证全局最优。
  图节点数固定为当前路网，不宣称动态跨规模泛化。
- **ACAC**：保留事件历史、集中Critic、宏动作与时间折扣；原每Agent独立编码器/GPT式联合标量Critic
  改为共享Movement编码器和小型集合注意力的逐路口Critic。Actor按本路口选项计算GAE，
  Critic按联合事件监督；与原联合优势对齐不完全相同，均在`async_learner.py`中明确。
  CPU采样随机发生器可跨设备恢复；同一合法Mask用于采样、重算logp和熵。
- **TRAMA**：保留VQ、训练轨迹聚类、因果类别预测、类别条件Q与QPLEX式duplex分解；
  轨迹描述加入前/后半段信息与码本频率，避免仅全局均值完全丢失粗粒度顺序；
  不使用游戏胜负标签/预训练轨迹分类器，改为训练数据内暖启动聚类；保留类别嵌入梯度。

所有方法保留合法相位、Movement Mask及完整循环历史。S2Q/TRAMA/DMCG当前仍有固定路口数量
组件；本轮范围是Grid5×5，不将网络可表达可变集合与Replay任意混合路网等同。
新图边与轨迹类别没有交通因果保证。方法名不构成ATT收益、泛化或论文创新性的证据。
