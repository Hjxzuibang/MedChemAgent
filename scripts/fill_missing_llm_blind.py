"""Fill in missing llm_blind results for existing multi-LLM result files."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--proposals", type=int, default=5)
    args = ap.parse_args()

    os.environ["MEDCHEM_CONFIG"] = str(Path(args.config).resolve())
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts"))

    from medchem_agent import config, pareto
    from medchem_agent.evaluate import Scorer
    from baseline import llm_blind_baseline, load_target

    model = config.get("llm", "model")
    slug = model.replace("/", "_")
    out_root = Path(args.out_dir) / slug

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

    for target in args.targets:
        for seed in args.seeds:
            f = out_root / target / f"seed_{seed}.json"
            if not f.exists():
                print(f"[skip missing file] {f}", flush=True)
                continue
            d = json.load(open(f))
            m = d.get("metrics", {})
            if m.get("llm_blind") and m["llm_blind"].get("agg") is not None:
                print(f"[ok] {f}", flush=True)
                continue
            meta = load_target(target)
            hit = meta["hit_smiles"]
            t0 = time.time()
            print(f"[llm_blind] {model} {target} seed {seed}", flush=True)
            scorer = Scorer(meta)
            raw = llm_blind_baseline(scorer, meta, hit, args.rounds * args.proposals, seed=seed)
            scorer.close()
            d.setdefault("raw", {})["llm_blind"] = raw
            d.setdefault("metrics", {})["llm_blind"] = metrics(raw)
            d["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
            with open(f, "w") as fh:
                json.dump(d, fh, indent=1)
            print(f"  saved {f} in {time.time()-t0:.0f}s agg={d['metrics']['llm_blind']}", flush=True)


if __name__ == "__main__":
    main()
