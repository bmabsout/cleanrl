# Conditioning for Action Policy Smoothness (CAPS)

## Overview

Policies trained with deep RL often produce jittery, high-frequency control signals, which is a problem on real hardware (motor heating, wear, and power draw). CAPS is a policy regularizer that encourages smooth state-to-action mappings. It adds two terms to the policy objective:

* a **temporal** term $L_T = D(\pi(s_t), \pi(s_{t+1}))$ that keeps consecutive actions close, and
* a **spatial** term $L_S = D(\pi(s), \pi(\bar{s}))$ with $\bar{s} \sim \mathcal{N}(s, \sigma)$ that keeps actions for similar states close,

where $D$ is a distance between actions, the Euclidean distance in the paper. The regularized objective is $J^{CAPS}_\pi = J_\pi - \lambda_T L_T - \lambda_S L_S$. CAPS changes nothing else about the underlying algorithm, so it can be added to both on-policy and off-policy methods.

Original paper:

* [Regularizing Action Policies for Smooth Control with Reinforcement Learning](https://arxiv.org/abs/2012.06644) (ICRA 2021)

Reference implementation and supplementary material:

* [Project page](https://ai.bu.edu/caps/)

## Implemented Variants

| Variants Implemented      | Description |
| ----------- | ----------- |
| :material-github: [`ppo_continuous_action_caps.py`](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action_caps.py), :material-file-document: [docs](/rl-algorithms/caps/#ppo_continuous_action_capspy) | PPO with CAPS, for Gymnasium MuJoCo, classic control, and dm_control. |
| :material-github: [`sac_continuous_action_caps.py`](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/sac_continuous_action_caps.py), :material-file-document: [docs](/rl-algorithms/caps/#sac_continuous_action_capspy) | SAC with CAPS, for Gymnasium MuJoCo and classic control. |

Below are our single-file implementations of CAPS:

## `ppo_continuous_action_caps.py`

The [ppo_continuous_action_caps.py](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action_caps.py) is [ppo_continuous_action.py](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py) plus the CAPS losses. Setting `--caps-lambda-t 0 --caps-lambda-s 0` recovers the original objective. Runs are not bit-identical to the base script, because the perturbation noise consumes random numbers.

### Usage

```bash
uv pip install ".[mujoco]"
python cleanrl/ppo_continuous_action_caps.py --help
python cleanrl/ppo_continuous_action_caps.py --env-id Pendulum-v1
python cleanrl/ppo_continuous_action_caps.py --env-id Hopper-v4 --caps-lambda-t 0.1 --caps-lambda-s 0.5
uv pip install ".[mujoco, dm_control]"
python cleanrl/ppo_continuous_action_caps.py --env-id dm_control/cartpole-balance-v0
```

### Explanation of the logged metrics

Same as [`ppo_continuous_action.py`](/rl-algorithms/ppo/#ppo_continuous_actionpy), plus:

* `losses/caps_temporal_loss`: the mean distance $D$ between the deterministic actions at consecutive states in the last minibatch. Because it is computed on fresh on-policy data, it doubles as a direct measure of how smooth the current policy is. Lower is smoother.
* `losses/caps_spatial_loss`: the mean distance $D$ between the deterministic actions at $s$ and at the perturbed state $\bar{s}$ in the last minibatch.

### Implementation details

1. The losses are applied to the deterministic action, which for PPO is the mean of the Gaussian policy. The log standard deviation is not regularized.
2. Successor states come from the rollout buffer: the successor of `obs[t]` is `obs[t + 1]` (or `next_obs` for the last step). Pairs that straddle an episode boundary are masked out of $L_T$, since with auto-resetting vector environments `obs[t + 1]` is then the first observation of a new episode.
3. The perturbation $\bar{s} = s + \sigma \epsilon$, $\epsilon \sim \mathcal{N}(0, I)$, is applied to the observations the network sees. In this script those are already normalized by `NormalizeObservation`, so `--caps-sigma` is in units of standard deviations of each observation dimension.
4. Gradients flow through both actions in each pair, as in the original implementation.
5. The perturbation and the action distance $D$ are the module-level functions `caps_perturbation` and `caps_action_distance`. To change them, for example to use per-dimension noise levels or to weight some action dimensions more than others, edit those two functions.
6. The default weights $\lambda_T = 0.01$ and $\lambda_S = 0.05$ are the paper's PPO values for Pendulum. The paper uses $\lambda_T = 0.1$ and $\lambda_S = 0.5$ for Reacher and Ant. Good values depend on the reward scale and on how much smoothness you need, so tune them per task. $\sigma$ should reflect the expected sensor noise or tolerance of the system.

## `sac_continuous_action_caps.py`

The [sac_continuous_action_caps.py](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/sac_continuous_action_caps.py) is [sac_continuous_action.py](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/sac_continuous_action.py) plus the CAPS losses on the actor update.

### Usage

```bash
uv pip install ".[mujoco]"
python cleanrl/sac_continuous_action_caps.py --help
python cleanrl/sac_continuous_action_caps.py --env-id Pendulum-v1
python cleanrl/sac_continuous_action_caps.py --env-id Hopper-v4
```

### Explanation of the logged metrics

Same as [`sac_continuous_action.py`](/rl-algorithms/sac/#sac_continuous_actionpy), plus `losses/caps_temporal_loss` and `losses/caps_spatial_loss` as defined above, computed on the replay batch used for the actor update.

### Implementation details

1. The losses are applied to the deterministic action $\tanh(\mu(s))$ before rescaling to the environment bounds, so the weights do not depend on the action range.
2. Successor states are the replay buffer's `next_observations`. These are always the true successor of the stored observation (the script already stores the final observation on truncation), so no masking is needed.
3. There is no observation normalization in this script, so `--caps-sigma` is in raw observation units.
4. As in the PPO script, the perturbation and the action distance are the functions `caps_perturbation` and `caps_action_distance`.
5. The default weights $\lambda_T = 0.1$ and $\lambda_S = 0.5$ are the paper's off-policy values for Reacher and Ant. The paper uses $\lambda_T = 1$ and $\lambda_S = 5$ for Pendulum.

## Experiment results

Benchmark results following the [RLops process](/contribution/#rlops-for-performance-impacting-changes) are pending.
