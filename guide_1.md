
Here’s a concrete way to build a PPO grid‑world demo by code, suitable for generating a short video/GIF for your slides.

## 1. Choose stack

A simple, standard choice:

- **Env:** MiniGrid (grid‑world, configurable) 【turn0search4】.
- **RL library:** Stable‑Baselines3 (PPO implementation, video utils) 【turn0search2】.
- **RL formalism reference (for slides):** PPO in Spinning Up / Wikipedia 【turn0search3】【turn0search26】.

## 2. Install dependencies

```bash
pip install "gymnasium[classic-control]" minigrid stable-baselines3[extra] ffmpeg-python
# ffmpeg itself must be installed via your OS package manager, e.g.:
#   macOS (brew): brew install ffmpeg
#   Ubuntu:       sudo apt-get install ffmpeg
```

- Gymnasium = RL API standard 【turn0search24】.
- MiniGrid = grid‑world envs following Gymnasium API 【turn0search4】【turn0search12】.
- SB3 = PPO implementation + `VecVideoRecorder` for videos 【turn0search2】【turn0search23】.

## 3. Define a simple grid‑world environment

Use a small empty grid; easy to visualize and fast to solve.

```python
import gymnasium as gym
import minigrid
from minigrid.wrappers import RGBImgPartialObsWrapper, ImgObsWrapper

def make_env():
    # Small, simple grid; agent must reach the green goal
    env = gym.make("MiniGrid-Empty-8x8-v0", render_mode="rgb_array")
    # Wrap to get image observations suitable for CNN policy
    env = RGBImgPartialObsWrapper(env)  # or use FullObsWrapper if you prefer
    env = ImgObsWrapper(env)
    return env
```

MiniGrid training tutorial uses exactly this pattern (MiniGrid + wrappers + PPO) 【turn0search0】【turn0search16】.

## 4. Train PPO on the grid world

Use Stable‑Baselines3 PPO with a CNN policy (since observations are images).

```python
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

# Vectorized env (SB3 expects VecEnv)
vec_env = DummyVecEnv([make_env])

# PPO with CNN policy
model = PPO(
    policy="CnnPolicy",
    env=vec_env,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    learning_rate=3e-4,
    clip_range=0.2,
    verbose=1,
)

# Train; adjust timesteps until behavior looks good
model.learn(total_timesteps=100_000)
model.save("ppo_minigrid_empty8x8")
vec_env.close()
```

This is essentially the same setup as the official MiniGrid+SB3 PPO example 【turn0search0】.

If you’re time‑constrained, you can also pull a pre‑trained MiniGrid PPO model from HuggingFace (SB3 RL Zoo) 【turn0search7】.

## 5. Record a video of the trained policy

Use `VecVideoRecorder` from SB3’s examples 【turn0search2】【turn0search23】.

```python
import os
from stable_baselines3.common.vec_env import VecVideoRecorder, DummyVecEnv

video_folder = "videos"
os.makedirs(video_folder, exist_ok=True)

# Recreate env with render_mode="rgb_array"
eval_env = DummyVecEnv([make_env])

# Wrap with video recorder; record from step 0
eval_env = VecVideoRecorder(
    eval_env,
    video_folder=video_folder,
    record_video_trigger=lambda step: step == 0,
    video_length=200,  # number of steps in the video
    name_prefix="ppo_minigrid_demo",
)

# Load trained model with this env
model = PPO.load("ppo_minigrid_empty8x8", env=eval_env)

obs = eval_env.reset()
for _ in range(200):
    action, _ = model.predict(obs, deterministic=True)
    obs, rewards, dones, infos = eval_env.step(action)

eval_env.close()
```

- Output: an `.mp4` file under `videos/ppo_minigrid_demo-step-0-to-step-200.mp4` (name pattern may vary slightly).
- Drop that file into your slides, or convert to GIF if you prefer.

## 6. What to expose in the demo (algorithm‑oriented)

While the video plays (or via screenshots of consecutive frames), you can:

1. **Connect trajectory collection to the PPO loop**  
   - Explain: PPO collects rollouts (state, action, reward, logprob) by running the current policy in this grid world 【turn0search3】【turn0search26】.  
   - Use the video to show one rollout episode.

2. **Show policy improvement over time**  
   - Train briefly, record an “early” model and a “later” model.  
   - Show that early PPO policy wanders randomly; later PPO policy goes almost straight to the goal.

3. **Highlight clipping**  
   - On slides, show the clipped objective  
     \[
       L^{\text{CLIP}}(\theta) = \mathbb{E}\big[\min(r(\theta)A,\,\mathrm{clip}(r(\theta),1-\epsilon,1+\epsilon)A)\big]\big].
     \]  
   - Explain: without clipping, updates can drastically change behavior; with clipping, PPO makes conservative updates but still improves.

4. **Optionally log probabilities / advantages**  
   - For a cleaner story, you can print action probabilities at some state before and after training:  
     - Before: nearly uniform over {up, down, left, right}.  
     - After: near‑deterministic toward the optimal move.

## 7. Optional: Live demo

If you want to run it live instead of playing a pre‑recorded video:

```python
env = make_env()
obs, _ = env.reset()
done = False
while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    env.render()  # may open a window depending on backend
    done = terminated or truncated
env.close()
```

Use this only if you trust the machine in the room; otherwise, stick to the `.mp4` from step 5.

---

If you want, you can also add a second tiny script that plots episode reward vs timesteps from SB3 logs, then walk through “learning curve + behavior video” together to explain PPO’s effect.
