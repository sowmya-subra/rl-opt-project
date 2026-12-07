# Part 3: Breakout agent (breakout)

## Executive summary

The Pong approach was transferred to a second game, Atari Breakout, to test whether the company's existing reinforcement learning pipeline generalizes to new titles. The code transferred with modest changes, and the trained agent scores 10.00 points per game, about 9.3 times the random baseline. However, learning plateaued early, training ran on reduced hardware for most of the run, and the agent reached only about a third of the human benchmark. The outcome supports reusing the pipeline, but shows that each new game carries real costs in compute, tuning and specialist judgment.

## Results

* Trained agent - 10.00 points per game over the 200 game greedy evaluation (no exploration, no learning).
* Random baseline - 1.07 points per game over 200 games (standard deviation 1.13, best game 6).
* Performance multiple - 9.3 times random play, and about 32% of the human benchmark of roughly 31 points reported in the DQN paper.
* Training volume - 10,117 games and 1,754,489 agent moves (about 7 million frames) over 10.0 logged hours.
* Typical training performance - the last 1,000 training games averaged 2.14 points, and the best single game scored 17.
* Reproducibility - rerunning the evaluation from the saved weights produced identical scores for all 200 games.

Files: results/breakout_train_log.csv, results/breakout_eval_200.csv, results/breakout_random_eval_200.csv, results/breakout_meta.json, models/breakout.weights.h5

## Method

* Algorithm - Deep Q Network (DQN) with experience replay, a separate target network and Double DQN targets, the same core method used for Pong in Part 1. The network learns to estimate the long run value of each button in each game state, then plays by choosing the button with the highest estimated value.
* Learning setup - discount factor 0.99, Adam optimizer with learning rate 0.0001, minibatches of 32 moves, Huber loss with gradient clipping, one gradient update every 4 moves, and a target network refresh every 10,000 moves.
* Exploration - epsilon greedy, decayed linearly from 1.0 (fully random) to 0.02 over the first 500,000 moves. The first 20,000 moves are random play that fills the replay memory before learning starts.
* Memory - a replay buffer holding the most recent 100,000 moves, sampled at random so that consecutive, highly correlated frames are not learned from in sequence.
* Inputs - each game frame is converted to grayscale, cropped to the play area and downsampled to 82 by 72 pixels, and the 4 most recent frames are stacked so the network can infer the ball's direction and speed.
* Reproducibility - fixed random seed 294 for training, and evaluation game i uses environment seed 10,000 + i, matching the conventions shared across all parts of the project.

## Adapting the pipeline to Breakout

Five Breakout specific changes were needed. Each one reflects game knowledge rather than new algorithmic work, and missing any of them would quietly prevent learning.

* Automatic FIRE - The ball only launches after FIRE is pressed, at the start and after every lost life. An environment wrapper presses it automatically, so the agent chooses from NOOP, RIGHT and LEFT, the same three buttons as Pong.
* Lost life as an episode boundary - Breakout gives five lives per game. During training only, each lost life is treated as the end of an episode, which makes the cost of a missed ball explicit in the learning target. Evaluation still plays full five life games.
* Reward clipping - Bricks are worth 1, 4 or 7 points depending on the row. Rewards are clipped to +1 during training to keep the learning targets on a stable scale. All reported scores are the real, unclipped game scores.
* Larger network - Pong was solved with the smaller Module 10 network. Breakout uses the class M13/M14 architecture (three convolution layers with 32, 64 and 64 filters, then 512 dense units) because the game state is more complex.
* Memory efficient replay storage - Grayscale frames cannot be bit packed like Pong's black and white frames, so each state is stored once as 8 bit integers and the next state is read from the following slot. This keeps the buffer near 2.4 GB instead of about 4.7 GB.

## Training outcome

* What worked - The agent clearly learned. Its 100 game running average rose from about 1.0 (random level) to above 2 by game 2,000, within the first hour of training, and peaked at 3.34 around game 7,218.
* What did not - Learning plateaued after game 2,000. The agent held at roughly 2 points per game for the remaining 8,000 games. About a third of later training games ended in exactly 120 moves with 0 points, the shortest games in the log, meaning the agent missed all five balls without returning any.

## Interpreting the results

* The evaluation score (10.0) is well above the training average (about 2) - The shared project setup turns sticky actions off, so the game is fully deterministic. A fixed greedy agent therefore plays the identical game every time, and all 200 evaluation games are the same (10 points in 369 moves, standard deviation 0). The Pong parts have the same property. During training, the network was updated every 4 moves and took a random action 2% of the time, so each training game differed. The 10.0 is a valid, reproducible result, but it reflects a single game path. The training average of about 2 is the more conservative estimate of typical performance.
* The random baseline (1.07) is below the DQN paper's figure (about 1.7) - The shared random agent picks uniformly from all four buttons, so some moves are FIRE presses with no effect once the ball is in play, and the paper used a different evaluation protocol. The comparison remains fair within this project because the random and trained agents ran in the identical environment.
* Two training restarts - The first came about 5 hours into the run. The most likely cause is that Colab's connection to Google Drive dropped: checkpoints after game 1,300 never reached Drive, even though training kept running, until a save finally crashed the run. Training resumed from game 1,300, losing roughly 4.5 hours of work. Checkpoints were then changed to save to Colab's local disk first and back up to Drive, so a storage failure could no longer stop training. The second restart came at game 6,700. A resumed run starts with an empty replay memory and plays 20,000 moves without learning while it refills, which explains the drop to 0 around game 6,800 and the recovery above 1.5 by game 7,128.

## Resource and cost profile

* Hardware constraint - The run started on a GPU at about 570,000 moves per hour. After the first crash, the free Colab GPU allowance had been used up, so the rest of the run used a CPU at about 160,000 moves per hour, roughly 3.5 times slower.
* Effect on training volume - The 10 hour cap allowed 1.75 million of the planned 2 million moves. That is about 7 million frames, roughly 14% of the 50 million frames used in the original DQN paper.
* True compute cost - Including the 4.5 hours lost to the first crash, the run consumed about 14.5 hours of compute, compared with 10.0 logged hours.

## Reusability across games and the RL expert decision

* Code reuse is high - The learning algorithm, training loop, checkpointing, logging and evaluation code transferred unchanged. Only the game interface and a few training settings needed rework.
* Performance reuse is low - The same method that beat Pong reached only a modest level on Breakout after 10 hours of training, and it plateaued well short of human play. A working pipeline does not guarantee a strong agent on a new game.
* Main constraints were compute and infrastructure, not code - Free tier hardware limits and an unreliable storage connection reduced effective training time by about a third. Dedicated GPU capacity and reliable storage would be a baseline requirement for production work.
* Expertise matters at two points - Identifying the Breakout specific changes required game knowledge, and moving past the plateau would require diagnosing and tuning the agent, which is specialist work. This supports budgeting for both compute and an experienced reinforcement learning practitioner if the company plans to cover many games.

## Key code chunks for the report

1. Automatic FIRE wrapper

```python
class BreakoutAutoFire(gym.Wrapper):
    FIRE = 1

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.lives = info["lives"]
        obs, _, _, _, info = self.env.step(self.FIRE)
        return obs, info

    def step(self, action):
        obs, r, terminated, truncated, info = self.env.step(action)
        life_lost = breakout_fire_needed(info, self.lives)
        self.lives = info["lives"]
        if life_lost and not (terminated or truncated):
            obs, r2, terminated, truncated, info = self.env.step(self.FIRE)
            r += r2
            self.lives = info["lives"]
        info["life_lost"] = life_lost
        return obs, r, terminated, truncated, info
```

2. Lost life as an episode boundary, plus reward clipping (training loop)

```python
done_for_learning = done or (hp["life_loss_done"] and info["life_lost"])
r_train = np.sign(r) if hp["clip_rewards"] else r
buffer.add(state, a, r_train, done_for_learning)
```

3. The M13/M14 network used for Breakout

```python
inp = Input(shape=STATE_SHAPE)
x = Conv2D(32, (8, 8), strides=4, activation="relu")(inp)
x = Conv2D(64, (4, 4), strides=2, activation="relu")(x)
x = Conv2D(64, (3, 3), strides=1, activation="relu")(x)
x = Flatten()(x)
x = Dense(512, activation="relu")(x)
out = Dense(N_ACTIONS, activation="linear")(x)
```
