"""Cross-engine independent validation: re-score our reported winning candidates
with GNINA.

The existing orthogonal validation (`orthogonal_validation.py`) only checks
smina against itself (different random seeds, same scoring function) -- it
answers "is smina reproducible?" but not "would an independent tool agree
with smina?". This script answers the latter by re-scoring the specific
molecules the paper reports as winners with GNINA (github.com/gnina/gnina),
which uses a CNN-based affinity/pose-scoring model trained independently of
AutoDock Vina's empirical force field -- a genuinely different scoring
approach, not another seed of the same one.

Scope: per target, exactly two molecules -- (1) the agent's best-aggregate
candidate (the number reported in the paper's Results table) and (2) the best
candidate from whichever baseline method scored highest on that target. This
is the minimal set needed to check whether an independent scoring engine
agrees with the reported head-to-head ranking.

What this validates and what it does not:
  - Validates: whether an independently trained scoring function agrees with
    smina's head-to-head ranking on the specific molecules reported in the
    paper.
  - Does NOT validate: biological/experimental binding affinity. Both smina
    and GNINA are computational estimates. This is cross-engine computational
    agreement, not wet-lab validation, and must not be described as the
    latter in the manuscript.

GNINA binary: set `GNINA_BIN` to a GNINA executable (v1.3.3 was used;
official prebuilt `gnina.cuda12.8.static` release, GitHub gnina/gnina). If the
binary links libcudnn dynamically, point `CUDNN_LIB_DIR` at a directory whose
`LD_LIBRARY_PATH` provides the required cuDNN library.

Run:
    python scripts/gnina_crossengine.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rdkit import Chem                                   # noqa: E402
from rdkit.Chem import AllChem                            # noqa: E402

TARGETS = ["EGFR", "CDK2", "ABL1", "BRAF", "VEGFR2", "SRC", "DDR1", "CDK16"]
METHODS = ["agent", "random", "greedy", "llm_blind", "ga", "gated_ga"]
BENCH_FILES = [
    "results/benchmark_v2.json",
    "results/benchmark_v2_new.json",
    "results/benchmark_v2_s345.json",
    "results/benchmark_v2_newtargets_s012.json",
    "results/benchmark_v2_newtargets_s345.json",
]
GNINA_BIN = Path(os.environ.get("GNINA_BIN", str(ROOT / "code" / "gnina" / "gnina")))
if not GNINA_BIN.exists():
    GNINA_BIN = Path(os.environ.get("GNINA_BIN", "gnina"))
CUDNN_LIB_DIR = os.environ.get("CUDNN_LIB_DIR", "")
WORKDIR = ROOT / "results" / "_gnina_workdir"
RESULT = ROOT / "results" / "gnina_crossengine.json"


def load_target(name: str) -> dict:
    with open(ROOT / "data" / "targets" / name / "target.json") as f:
        return json.load(f)


def collect_pool():
    """Merge all benchmark files into {target: {seed: {method: [...]}}}."""
    raw = {}
    for f in BENCH_FILES:
        path = ROOT / f
        if not path.exists():
            continue
        d = json.load(open(path))
        for tgt, seeds in d["raw"].items():
            raw.setdefault(tgt, {}).update(seeds)
    return raw


def candidate_pool(raw):
    """Per target: exactly two molecules -- (1) our agent's best-aggregate
    candidate across all 6 seeds (the number the paper actually reports),
    and (2) the best candidate from whichever single baseline method has
    the highest best-aggregate score on this target (the molecule our
    reported winner is implicitly being compared against). This is the
    minimal set needed to check cross-engine ranking agreement, not a
    robustness check of the full candidate pool."""
    pool = {}
    for tgt in TARGETS:
        best_agent = None  # (aggregate, smiles, affinity)
        best_baseline = None  # (aggregate, smiles, affinity, method)
        for seed, methods in raw.get(tgt, {}).items():
            for m in METHODS:
                cands = [c for c in methods.get(m, []) if c.get("affinity") is not None]
                if not cands:
                    continue
                top = max(cands, key=lambda c: c.get("aggregate") or 0)
                agg = top.get("aggregate") or 0
                if m == "agent":
                    if best_agent is None or agg > best_agent[0]:
                        best_agent = (agg, top["smiles"], top["affinity"])
                else:
                    if best_baseline is None or agg > best_baseline[0]:
                        best_baseline = (agg, top["smiles"], top["affinity"], m)

        entries = {}
        if best_agent is not None:
            agg, smi, aff = best_agent
            entries[smi] = {"smina_affinity": aff, "smina_aggregate": agg,
                             "source_methods": ["agent"], "role": "agent_best"}
        if best_baseline is not None:
            agg, smi, aff, m = best_baseline
            if smi in entries:
                entries[smi]["source_methods"].append(m)
                entries[smi]["role"] = "agent_best+baseline_best (same molecule)"
            else:
                entries[smi] = {"smina_affinity": aff, "smina_aggregate": agg,
                                 "source_methods": [m], "role": f"baseline_best ({m})"}
        pool[tgt] = entries
    return pool


def embed_ligand(smi: str, sdf_path: Path, seed: int = 42) -> bool:
    """3D-embed a SMILES to an SDF file for GNINA input. Returns False on
    failure (invalid SMILES / embedding failure), consistent with the
    EmbedMolecule seed-fix precedent elsewhere in this project (fixed seed to
    avoid the non-determinism bug found during the LIDDiA/ChemCrow audit)."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return False
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDG()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        return False
    try:
        AllChem.MMFFOptimizeMolecule(mol)
    except Exception:
        pass  # optimization failure is non-fatal; use the embedded geometry as-is
    Chem.MolToMolFile(mol, str(sdf_path))
    return True


def run_gnina(ligand_sdf: Path, receptor_pdb: str, center, size, out_sdf: Path, log_path: Path,
              gpu_id: int = 0):
    """Run one GNINA docking+CNN-rescoring call. Returns (cnn_affinity,
    cnn_pose_score, vina_affinity_of_cnn_best_pose, best_forcefield_affinity_any_pose),
    or (None, None, None, None) on failure."""
    env = dict(os.environ)
    if CUDNN_LIB_DIR:
        env["LD_LIBRARY_PATH"] = CUDNN_LIB_DIR + ":" + env.get("LD_LIBRARY_PATH", "")
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    cmd = [
        str(GNINA_BIN),
        "-r", receptor_pdb,
        "-l", str(ligand_sdf),
        "--center_x", str(center[0]), "--center_y", str(center[1]), "--center_z", str(center[2]),
        "--size_x", str(size[0]), "--size_y", str(size[1]), "--size_z", str(size[2]),
        "--cnn_scoring", "rescore",
        "--seed", "42",
        "-o", str(out_sdf),
    ]
    with open(log_path, "w") as logf:
        proc = subprocess.run(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, timeout=300)
    if proc.returncode != 0 or not out_sdf.exists():
        return None, None, None, None
    return _best_pose_scores(out_sdf)


def _best_pose_scores(sdf_path: Path):
    """Extract both (1) the CNN-best pose's (CNNaffinity, CNNscore,
    minimizedAffinity) and (2) the force-field-best pose's minimizedAffinity,
    from a multi-pose GNINA output SDF. These are NOT always the same pose --
    GNINA's CNN scoring and its Vina-style force-field affinity can rank
    poses differently for the same molecule (confirmed on this run: e.g. one
    molecule's CNN-top pose had minimizedAffinity=-6.48 while a lower-ranked
    pose by CNN score had minimizedAffinity=-9.46). Reporting only the
    CNN-best pose's force-field affinity would silently conflate the two
    scoring criteria and produce a misleading "GNINA force-field affinity"
    number. Both are returned explicitly instead."""
    cnn_best = None  # (cnn_aff, cnn_score, affinity_of_this_pose)
    ff_best_affinity = None  # best (most negative) minimizedAffinity across all poses
    with Chem.rdBase.BlockLogs():
        for m in Chem.SDMolSupplier(str(sdf_path)):
            if m is None:
                continue
            try:
                cnn_aff = float(m.GetProp("CNNaffinity")) if m.HasProp("CNNaffinity") else None
                cnn_score = float(m.GetProp("CNNscore")) if m.HasProp("CNNscore") else None
                vina_aff = float(m.GetProp("minimizedAffinity")) if m.HasProp("minimizedAffinity") else None
            except ValueError:
                continue
            if vina_aff is not None and (ff_best_affinity is None or vina_aff < ff_best_affinity):
                ff_best_affinity = vina_aff
            if cnn_aff is None:
                continue
            if cnn_best is None or cnn_aff > cnn_best[0]:  # higher CNNaffinity = better
                cnn_best = (cnn_aff, cnn_score, vina_aff)
    if cnn_best is None:
        return None, None, None, ff_best_affinity
    return cnn_best[0], cnn_best[1], cnn_best[2], ff_best_affinity


def process_target(tgt: str, mols: dict, gpu_id: int) -> dict:
    """Score every candidate for one target on a fixed GPU. Returns the
    per-molecule result dict for this target."""
    meta = load_target(tgt)
    center = tuple(meta["box_center"])
    size = tuple(meta["box_size"])
    receptor = str(ROOT / meta["receptor_pdb"]) if not Path(meta["receptor_pdb"]).is_absolute() else meta["receptor_pdb"]
    tgt_out = {}
    for i, (smi, info) in enumerate(mols.items()):
        sdf_in = WORKDIR / f"{tgt}_{i}_lig.sdf"
        sdf_out = WORKDIR / f"{tgt}_{i}_dock.sdf"
        log_path = WORKDIR / f"{tgt}_{i}.log"
        if not embed_ligand(smi, sdf_in):
            tgt_out[smi] = {**info, "gnina_error": "3D embedding failed"}
            continue
        try:
            cnn_aff, cnn_score, gnina_vina_aff_cnn_pose, gnina_ff_best_aff = run_gnina(
                sdf_in, receptor, center, size, sdf_out, log_path, gpu_id=gpu_id)
        except subprocess.TimeoutExpired:
            tgt_out[smi] = {**info, "gnina_error": "timeout"}
            continue
        if cnn_aff is None:
            tgt_out[smi] = {**info, "gnina_error": "no valid pose returned"}
            continue
        tgt_out[smi] = {
            **info,
            "gnina_cnn_affinity": cnn_aff,
            "gnina_cnn_pose_score": cnn_score,
            "gnina_vina_affinity_of_cnn_pose": gnina_vina_aff_cnn_pose,
            "gnina_best_forcefield_affinity": gnina_ff_best_aff,
        }
    n_ok = sum(1 for v in tgt_out.values() if "gnina_cnn_affinity" in v)
    print(f"  {tgt} (gpu {gpu_id}): {n_ok}/{len(tgt_out)} molecules scored successfully", flush=True)
    return tgt_out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="*", default=TARGETS)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", default=str(RESULT))
    args = ap.parse_args()

    raw = collect_pool()
    pool = candidate_pool(raw)
    total = sum(len(pool.get(t, {})) for t in args.targets)
    print(f"Cross-engine validation: re-scoring {total} reported winning "
          f"molecules (agent-best + baseline-best per target) across "
          f"{len(args.targets)} targets with GNINA (GPU {args.gpu})", flush=True)

    WORKDIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for tgt in args.targets:
        out[tgt] = process_target(tgt, pool.get(tgt, {}), args.gpu)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {out_path}")

    print("\nPer-target head-to-head check (does GNINA agree agent beats baseline?):")
    print("(win/loss judged on the paper's actual metric -- aggregate score --")
    print(" not raw affinity; GNINA has no aggregate equivalent, so GNINA's")
    print(" verdict uses CNN affinity as the closest independent proxy)")
    for tgt in args.targets:
        entries = out.get(tgt, {})
        agent_e = next((v for v in entries.values() if v.get("role") == "agent_best"), None)
        base_e = next((v for v in entries.values() if "baseline_best" in (v.get("role") or "")), None)
        if agent_e is None or base_e is None or "gnina_cnn_affinity" not in agent_e \
                or "gnina_cnn_affinity" not in base_e:
            print(f"  {tgt}: incomplete (agent or baseline scoring failed)")
            continue
        smina_agrees = agent_e["smina_aggregate"] > base_e["smina_aggregate"]  # higher aggregate = better
        gnina_agrees = agent_e["gnina_cnn_affinity"] > base_e["gnina_cnn_affinity"]  # higher CNN affinity = better
        flip = "FLIPPED" if smina_agrees != gnina_agrees else "consistent"
        print(f"  {tgt}: paper (aggregate) says agent {'wins' if smina_agrees else 'loses'}, "
              f"GNINA CNN affinity says agent {'wins' if gnina_agrees else 'loses'} -> {flip}")


if __name__ == "__main__":
    main()
