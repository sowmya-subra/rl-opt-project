# Member B — Pong Reinforcement Learning (Part 2)

## Approach
- Implemented a Double DQN agent using the group's shared TensorFlow/Keras architecture.
- Initialized fresh model weights independently of Part 1.
- Used Pong image preprocessing and four stacked frames.
- Used experience replay, epsilon-greedy exploration, and a target network.
- Trained for 300 complete Pong games, below the 5,000-game maximum.

## Training
- Saved model checkpoints every 100 games.
- Selected the saved game-300 checkpoint for final evaluation.
- Training was conducted using Google Colab.
- Training scores improved from negative values to positive values.

## Evaluation
- Evaluated the saved agent over 200 games without additional training.
- Reported average score: +21.00.
- Repeated evaluation with reloaded weights and fixed seeds.
- All 200 scores matched between the two runs.

## Limitations
- Training stopped after 300 games rather than 5,000 due to computational cost.
- The unusually perfect evaluation score requires an additional review
  of Pong action mapping, scoring, and environment configuration.
- Results reflect the selected game-300 checkpoint.

## Key Implementation
- The shared train_agent function handles model training and checkpointing.
- The Pong5kPolicy class loads observations and selects greedy actions.
- The shared evaluate function measures performance over 200 games.
