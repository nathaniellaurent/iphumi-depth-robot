"""Stage 5: normalization statistics for RELATIVE actions -> meta/stats.json.

Why this exists:
  convert.py stores ABSOLUTE actions a_t = [pose9(T_t), w_t]. During training the processor step turns
  every 32-step chunk into poses relative to its first step, A_k = T_t^{-1} T_{t+k}, and only THEN runs
  the normalizer. The normalizer reads meta/stats.json, which LeRobot filled at finalize() with stats of
  the absolute poses. So the action stats must be recomputed over relative chunks, the same way.

IN   <root>/data/**/*.parquet    columns index, episode_index, action (N, 10) absolute
     <root>/meta/stats.json      written by LeRobot at finalize()
OUT  <root>/meta/stats.json      with
       "action":            stats of every step of every full relative chunk (N_chunks * H rows), and
                            "per_row_q01" / "per_row_q99" (H, 10): the same quantiles for each row k of the
                            chunk on its own (used when the policy's action_scaling is "per_row_q01_q99")
       "action", "observation.state": the 6D rotation dims (3..8) set to an identity normalization
       "observation.state": "scaling_q01" / "scaling_q99" (10,): exact 1st / 99th percentiles of every dim, the
                            rotation too (used when the policy's state_scaling is "q01_q99")
     <root>/meta/stats_absolute.json   LeRobot's original file, saved once (reruns start from it)

--episodes: compute everything (actions and state) on these episodes only, e.g. the training ones when the
held-out episodes must not shape the scaling. Without it the state's min / max / mean / std are LeRobot's, over
every episode.

Run:  python scripts/03_compute_stats.py --root data/lerobot/test --chunk-size 32 [--episodes 0-195]
"""
from iphumi_vla.data.stats import main

if __name__ == "__main__":
    main()
