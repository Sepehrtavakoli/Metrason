# Metrason — Sepehr Tavakoli - 403222079

## Project Strusture
```
README.md
requirements.txt, install.sh, run_tests.sh, run_demo.sh, run_experiments.sh
docs/
  01_problem_original.md       Problme explenation
  02_problem_proposed.md       Problme in proposed way
  03_eval_model_design.md      
  04_evaluation_report.md     
  05_chat_transcripts.md      
metrason/
  config.py    Game Settings
  game.py      (Indepent from Envy)
  env.py       
  agent.py     
  features.py  
learning/      Regression ridge
evaluation/    
demo/         
models/        Trained Model
results/       
tests/         (17 tests successfuly examed)
```

## Install
```bash
./install.sh && source .venv/bin/activate     
```

## Run
```bash
./run_tests.sh                                           
./run_demo.sh                                            # Orange (you) and pink (enemy)
./run_demo.sh --p1 alphabeta --p2 random --watch         # Alpha-Beta VS Random
./run_demo.sh --p1 alphabeta --p2 greedy --width 15 --hats 3 --watch
./run_demo.sh --width 21 --hats 5 --depth 3              # Proposed way
./run_experiments.sh                                     # Training models
```
Demo Instructions : `b ROW IDX` (Brick)، `h ROW IDX` (Brick + Hat )، `t ROW IDX` (Taking hat off)، `l` (Legal actions list)، `q` (exit).

## Code sample
```python
from metrason import MetrasonEnv, AlphaBetaAgent, HandcraftedEval, GameConfig

env = MetrasonEnv(GameConfig(width=15, num_hats=3))
env.reset(seed=0)
agent = AlphaBetaAgent(env.game, HandcraftedEval(env.game), depth=3)
done = False
while not done:
    action = agent.choose_action(env.state)       
    _, reward, done, info = env.step(action)
print(info)                                       # {'winner': ..., 'reason': ...}
``
