"""Run LLM-dependent methods (agent and llm_blind) for one model.

The model and endpoint are taken from the config file selected via the
MEDCHEM_CONFIG environment variable (or --config, which sets it before the
package is imported). Results are written per (target, seed) so that jobs can
be sharded and resumed safely.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="YAML config; sets MEDCHEM_CONFIG")
    ap.add_argument("--model", default=None, help="override llm.model")
    ap.add_argument("--targets", nargs="+", default=["EGFR", "CDK2", "ABL1", "BRAF", "VEGFR2", "SRC"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+", default=["agent", "llm_blind"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--proposals", type=int, default=5)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if args.config:
        os.environ["MEDCHEM_CONFIG"] = str(Path(args.config).resolve())
    if args.model:
        os.environ["MEDCHEM_MODEL_OVERRIDE"] = args.model

    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts"))

    from medchem_agent import config, pareto
    from medchem_agent.agent import MedChemAgent
    from medchem_agent.evaluate import Scorer
    from baseline import llm_blind_baseline, load_target

    model = config.get("llm", "model")
    base_url = config.get("llm", "base_url")

    def metrics(cands):
        scored = [c for c in cands if c.get("affinity") is not None]
        if not scored:
            return None
        agg_best = max(scored, key=lambda c: c.get("aggregate") or 0)
        gated = pareto.docking_best_gated(scored)
        front = pareto.pareto_front_raw(scored)
        return {
            "n": len(scored),
            "agg": round(agg_best.get("aggregate") or 0, 4),
            "agg_dock": round(agg_best.get("affinity"), 3),
            "dock_gated": round(gated["affinity"], 3) if gated else None,
            "dock_gated_dl": round(pareto.druglikeness(gated), 3) if gated else None,
            "hypervolume": round(pareto.hypervolume(front), 4),
            "diversity": round(pareto.diversity(scored), 4),
        }

    slug = model.replace("/", "_")
    out_root = Path(args.out_dir) / slug
    out_root.mkdir(parents=True, exist_ok=True)

    for target in args.targets:
        for seed in args.seeds:
            out_file = out_root / target / f"seed_{seed}.json"
            if args.resume and out_file.exists():
                print(f"[skip] {out_file}", flush=True)
                continue
            out_file.parent.mkdir(parents=True, exist_ok=True)
            print(f"\n=== model={model} target={target} seed={seed} ===", flush=True)
            t0 = time.time()
            meta = load_target(target)
            hit = meta["hit_smiles"]
            raw, met = {}, {}
            try:
                if "agent" in args.methods:
                    print("  [agent] running...", flush=True)
                    ag = MedChemAgent(meta, use_rag=True, verbose=True)
                    raw["agent"] = ag.run(hit, max_rounds=args.rounds,
                                          proposals_per_round=args.proposals)
                    met["agent"] = metrics(raw["agent"])
                if "llm_blind" in args.methods:
                    print("  [llm_blind] running...", flush=True)
                    scorer = Scorer(meta)
                    raw["llm_blind"] = llm_blind_baseline(
                        scorer, meta, hit, args.rounds * args.proposals, seed=seed)
                    scorer.close()
                    met["llm_blind"] = metrics(raw["llm_blind"])
                payload = {
                    "model": model,
                    "base_url": base_url,
                    "target": target,
                    "seed": seed,
                    "rounds": args.rounds,
                    "proposals": args.proposals,
                    "methods": args.methods,
                    "elapsed_sec": round(time.time() - t0, 1),
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "raw": raw,
                    "metrics": met,
                }
                with open(out_file, "w") as f:
                    json.dump(payload, f, indent=1)
                print(f"  saved {out_file} in {payload['elapsed_sec']}s", flush=True)
            except Exception as e:  # noqa: BLE001
                err = {"model": model, "target": target, "seed": seed,
                       "error": repr(e), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
                with open(out_root / target / f"seed_{seed}.error.json", "w") as f:
                    json.dump(err, f, indent=1)
                print(f"  ERROR {e!r}", flush=True)


if __name__ == "__main__":
    main()
