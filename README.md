# Gomoku Reinforcement Learning Final Project

Final project submission for Group 5. The repository contains three Gomoku AI implementations, pretrained model checkpoints, and the final report/presentation materials.

## Repository Layout

```text
docs/
  RL_FinalReport_Group5.pdf
  RL_Pre_Group5.pptx

src/
  alphazero_mcts/
    AlphaZero-style Gomoku agent with MCTS, residual network backbone, self-play training, evaluation, and Pygame UI.

  alphazero_se_resnet/
    Improved AlphaZero/MCTS implementation using an SE-ResNet policy-value network, 15x15 board, 400-800 MCTS simulations, and self-play training.

  ppo_gomoku/
    PPO-based Gomoku agent with actor-critic network, heuristic reward shaping, parallel rollout configuration, and UI/evaluation modes.
```

## Main Highlights

- Game: Gomoku / Five-in-a-row, primarily on a 15x15 board.
- Algorithms: AlphaZero-style self-play with MCTS, SE-ResNet policy-value network, and PPO actor-critic baseline.
- Training: parallel self-play, replay buffers, policy/value losses, data augmentation, checkpointing, and pretrained models.
- Deliverables: source code, pretrained weights, final report, and presentation slides.

## Quick Start

Create and activate a Python environment, then install dependencies for the implementation you want to run:

```bash
cd src/alphazero_se_resnet
pip install -r requirements.txt
python test_model.py
```

For training:

```bash
cd src/alphazero_se_resnet
python train_V3.py
```

Other implementations have their own README files and requirements files under their respective directories.
