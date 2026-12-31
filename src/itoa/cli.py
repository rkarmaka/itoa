"""Command-line validation and analysis."""
import argparse
import json
from . import Dataset,Reference,Analysis
from .analysis import Results


def _environment_commands(args):
    """paths / preflight / manifests / registry / site: environment-tier commands with diagnostics instead of tracebacks."""
    import sys
    from pathlib import Path
    from .paths import ConfigError, load_paths
    try:
        paths = load_paths(repo_root=args.repo_root, config_file=args.config_file)
    except ConfigError as e:
        print(f'Invalid path configuration: {e}', file=sys.stderr)
        return 2
    if args.command == 'paths':
        problems = paths.validate()
        if args.json:
            print(json.dumps(dict(paths.as_dict(), problems=problems), indent=1))
        else:
            for k, v in paths.as_dict().items():
                if k not in ('sources', 'datasets'):
                    print(f'{k:13s} {v}' + (f'  [{paths.sources[k]}]' if k in paths.sources else ''))
            for ds, d in paths.datasets.items():
                print(f'dataset {ds:5s} {d}')
            for pr in problems:
                print(f'PROBLEM: {pr}')
        return 2 if problems else 0
    if args.command == 'registry':
        from .manifests import load_manifests
        from .preflight import MANIFESTS_REL, REGISTRY_REL, _locate
        from .registry import load_registry, validate_registry
        try:
            reg = load_registry(_locate(paths.repo_root, REGISTRY_REL))
            found = load_manifests(_locate(paths.repo_root, MANIFESTS_REL))
        except (ConfigError, ValueError) as e:
            print(f'Cannot load the registry or manifests: {e}', file=sys.stderr)
            return 2
        problems = validate_registry(reg, found, repo_root=paths.repo_root)
        if args.json:
            print(json.dumps(dict(studies=len(reg['studies']), experiments=len(reg['experiments']), datasets=len(found),
                                  problems=problems), indent=1))
        else:
            print(f"{len(reg['studies'])} studies, {len(reg['experiments'])} experiments, {len(found)} dataset manifests")
            for pr in problems:
                print(f'PROBLEM: {pr}')
            print('registry valid' if not problems else f'{len(problems)} problem(s)')
        return 1 if problems else 0
    if args.command == 'site':
        from .site import SiteError, build_site
        try:
            summary = build_site(paths, out=args.out, figure_roots=args.figures_root or [], copy_figures=args.copy_figures)
        except (ConfigError, ValueError, SiteError) as e:
            print(f'Cannot build the site: {e}', file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(summary, indent=1))
        else:
            print(f"{summary['datasets']} dataset pages ({summary['datasets_with_analyses']} used by an analysis), "
                  f"{summary['analyses']} studies and experiments, {summary['figures']} figures, "
                  f"{summary['documents']} rendered documents")
            print(f"searched for figures in: {', '.join(summary['searched'])}")
            print(f"open {summary['index']}")
        return 0
    if args.command == 'references':
        from .references import ReferenceAssetError, check_assets, fetch_assets, load_reference_catalog
        try:
            catalog = load_reference_catalog(paths=paths)
        except ReferenceAssetError as e:
            print(f'Cannot load Reference Asset catalog: {e}', file=sys.stderr)
            return 2
        action = args.ref_action
        if action == 'list':
            rows = [dict(id=aid, **entry) for aid, entry in sorted(catalog['assets'].items())
                    if args.include_optional or not entry.get('optional', False)]
            if args.json:
                print(json.dumps({'schema': catalog['schema'], 'assets': rows,
                                  'compartment_presets': sorted(catalog.get('compartment_presets', {}))}, indent=1))
            else:
                for r in rows:
                    opt = ' [optional]' if r.get('optional') else ''
                    print(f"{r['id']:24s} {r['kind']:22s} {r['genome_build']:5s} {r['root']}/{r['path']}{opt}")
            return 0
        if action == 'check':
            try:
                rows = check_assets(catalog, paths, asset_ids=args.assets or None,
                                    checksums=args.checksums, include_optional=args.include_optional)
            except ReferenceAssetError as e:
                print(f'Reference Asset error: {e}', file=sys.stderr)
                return 2
            bad = [r for r in rows if r['status'] in ('missing', 'mismatch', 'invalid')]
            if args.json:
                print(json.dumps({'assets': rows, 'ok': not bad}, indent=1))
            else:
                for r in rows:
                    print(f"[{r['status']:20s}] {r['id']:24s} ({r['genome_build']}) {r['relative_path']} — {r['detail']}")
                print('all checked Reference Assets ok' if not bad else f'{len(bad)} Reference Asset problem(s)')
            return 1 if bad else 0
        if action == 'fetch':
            try:
                rows = fetch_assets(catalog, paths, asset_ids=args.assets or None,
                                    include_optional=args.include_optional)
            except ReferenceAssetError as e:
                print(f'Reference Asset fetch failed: {e}', file=sys.stderr)
                return 1
            if args.json:
                print(json.dumps({'assets': rows}, indent=1))
            else:
                for r in rows:
                    sha = r.get('actual_sha256') or r.get('expected_sha256') or ''
                    size = r.get('actual_bytes')
                    extra = f' ({size} bytes, sha256={sha[:12]}...)' if size is not None and sha else ''
                    print(f"[{r['action']:16s}] {r['id']:24s} {r['relative_path']}{extra}")
            return 0
        return 2
    if args.command == 'onboard':
        from .onboard import OnboardMissingError, OnboardUnsupportedError, onboard_dataset
        try:
            res = onboard_dataset(args.dataset, paths=paths, out_path=args.out, force=args.force, write=not args.dry_run)
        except OnboardMissingError as e:
            print(f'Cannot onboard {args.dataset}: {e}', file=sys.stderr)
            return 2
        except OnboardUnsupportedError as e:
            print(f'Unsupported dataset format for {args.dataset}: {e}', file=sys.stderr)
            return 1
        except (ConfigError, ValueError) as e:
            print(f'Onboarding error for {args.dataset}: {e}', file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps({k: v for k, v in res.items() if k != 'recipe'}, indent=1))
        else:
            action = 'Wrote draft recipe' if res['written'] else 'Dry-run draft recipe'
            print(f"{action}: {res['recipe_path']}")
            print(f"  dataset={res['dataset']} populations={res['populations']} scale={res['inferred_scale']} "
                  f"key_match={res['sample_key_match_fraction']:.1%} unresolved={res['unresolved_count']}")
        return 0
    if args.command == 'study':
        from .studies import (
            StudyConfigError,
            check_study_design,
            load_study_config,
            run_study,
            validate_study_config,
        )
        action = args.study_action
        if action == 'validate':
            try:
                cfg, spath = load_study_config(args.study, paths=paths)
                errs = validate_study_config(cfg, paths=paths)
            except (ConfigError, StudyConfigError) as e:
                print(f'Cannot validate study config: {e}', file=sys.stderr)
                return 2
            if args.json:
                print(json.dumps({'study': cfg.get('id'), 'path': str(spath), 'valid': not errs, 'problems': errs}, indent=1))
            else:
                print(f"{cfg.get('id')}: " + ('valid' if not errs else 'INVALID'))
                for e in errs:
                    print(f'  - {e}')
            return 1 if errs else 0
        if action == 'run':
            if args.check:
                try:
                    info = check_study_design(args.study, paths=paths, populations=args.population or None)
                except (ConfigError, StudyConfigError, ValueError) as e:
                    print(f'Study design check failed: {e}', file=sys.stderr)
                    return 2
                print(json.dumps(info, indent=1, default=str))
                return 0
            try:
                summary = run_study(
                    args.study,
                    paths=paths,
                    models=args.model or None,
                    populations=args.population or None,
                    out_dir=args.out,
                    overwrite=args.overwrite,
                )
            except FileExistsError as e:
                print(str(e), file=sys.stderr)
                return 2
            except (ConfigError, StudyConfigError, ValueError) as e:
                print(f'Study run failed: {e}', file=sys.stderr)
                return 2
            if args.json:
                print(json.dumps(summary, indent=1, default=str))
            else:
                print(f"Completed study {summary['id']} ({summary['standing']}) -> {summary['output']}")
                for pname, pinfo in summary['population_runs'].items():
                    models_str = ', '.join(f"{m}(n={v['n_evaluation']})" for m, v in pinfo['models'].items())
                    print(f"  {pname}: ref={pinfo['reference']['n_reference']} | models: {models_str}")
                if summary.get('paired_contrast'):
                    pc = summary['paired_contrast']
                    print(f"  paired {pc['population_a']} vs {pc['population_b']}: n_pairs={pc['n_paired_eval']} -> {pc['output']}")
            return 0
        return 2
    if args.command == 'synthesis':
        from .synthesis import SynthesisError, synthesize_studies
        try:
            ledger = synthesize_studies(
                args.studies or None,
                paths=paths,
                studies_dir=args.studies_dir,
                out_dir=args.out,
                overwrite=args.overwrite,
            )
        except (ConfigError, SynthesisError, FileExistsError, ValueError) as e:
            print(f'Synthesis failed: {e}', file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(ledger, indent=1, default=str))
        else:
            pre = ledger['verdict_totals']['prespecified_replication']
            exp = ledger['verdict_totals']['exploratory']
            print(f"Wrote Replication Ledger ({len(ledger['studies'])} studies) -> {ledger['outputs']['markdown']}")
            print(f"  prespecified_replication: {pre}")
            print(f"  exploratory:              {exp}")
        return 0
    if args.command == 'paired':
        from .paired_studies import (
            PairedStudyError,
            discover_paired_studies,
            load_paired_study_config,
            run_paired_study,
            validate_paired_study_config,
        )
        if args.paired_action == 'list':
            for p in discover_paired_studies(paths=paths):
                cfg, _ = load_paired_study_config(p, paths=paths)
                print(f"{cfg['id']:36s} {cfg['standing']:25s} {cfg['dataset_a']}:{cfg['population_a']} vs {cfg['dataset_b']}:{cfg['population_b']}")
            return 0
        if not args.paired_study:
            print('paired study ID or path is required for validate/run', file=sys.stderr)
            return 2
        if args.paired_action == 'validate':
            try:
                cfg, _ = load_paired_study_config(args.paired_study, paths=paths)
                errs = validate_paired_study_config(cfg, paths=paths)
            except (ConfigError, PairedStudyError) as e:
                print(f'Cannot validate {args.paired_study}: {e}', file=sys.stderr)
                return 2
            if errs:
                print(f'{args.paired_study}: INVALID')
                for e in errs:
                    print(f'  - {e}')
                return 1
            print(f'{args.paired_study}: valid')
            return 0
        try:
            manifest = run_paired_study(args.paired_study, paths=paths, overwrite=args.overwrite)
        except (ConfigError, PairedStudyError, ValueError) as e:
            print(f'Paired study run failed: {e}', file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(manifest, indent=1, default=str))
        else:
            print(
                f"Completed paired study {manifest['id']} ({manifest['standing']}) -> {manifest['output']} "
                f"(n_ref={manifest['n_ref_pairs']}, n_eval={manifest['n_eval_pairs']}, probes={manifest['n_shared_probes']:,})"
            )
        return 0
    if args.command == 'developmental':
        from .developmental import (
            DevelopmentalStudyError,
            discover_developmental_studies,
            load_developmental_study_config,
            run_developmental_study,
            validate_developmental_study_config,
        )
        if args.dev_action == 'list':
            for p in discover_developmental_studies(paths=paths):
                cfg, _ = load_developmental_study_config(p, paths=paths)
                print(f"{cfg['id']:36s} {cfg['standing']:25s} {cfg['dataset']}:{cfg['population']}")
            return 0
        if not args.dev_study:
            print('developmental study ID or path is required for validate/run', file=sys.stderr)
            return 2
        if args.dev_action == 'validate':
            try:
                cfg, _ = load_developmental_study_config(args.dev_study, paths=paths)
                errs = validate_developmental_study_config(cfg, paths=paths)
            except (ConfigError, DevelopmentalStudyError) as e:
                print(f'Cannot validate {args.dev_study}: {e}', file=sys.stderr)
                return 2
            if errs:
                print(f'{args.dev_study}: INVALID')
                for e in errs:
                    print(f'  - {e}')
                return 1
            print(f'{args.dev_study}: valid')
            return 0
        try:
            manifest = run_developmental_study(args.dev_study, paths=paths, overwrite=args.overwrite)
        except (ConfigError, DevelopmentalStudyError, ValueError) as e:
            print(f'Developmental study run failed: {e}', file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(manifest, indent=1, default=str))
        else:
            v1 = manifest['v1_verdict']
            ep = v1['endpoint_metrics']
            rs = manifest['reversal_summary']
            rho_val = rs.get('spearman_rho_D')
            rho_str = f"{float(rho_val):+.3f}" if (rho_val is not None and rs.get('status') != 'not_testable' and float(rho_val) == float(rho_val)) else 'not_testable'
            print(
                f"Completed developmental study {manifest['id']} ({manifest['standing']}) -> {manifest['output']} "
                f"[V1={v1['status']}, D={ep['D']:.5f}, share_Bc={100*ep['systematic_share_bc']:.1f}%, "
                f"share_KL={100*ep['systematic_share_kl']:.1f}%, rho_rev={rho_str}]"
            )
        return 0
    if args.command == 'xc':
        from .xc_study import XCStudyError, run_xc_concordance
        try:
            manifest = run_xc_concordance(
                paths=paths,
                out_dir=args.out,
                min_age=args.min_age,
                min_donors=args.min_donors,
                min_age_span=args.min_age_span,
                seed=args.seed,
                overwrite=args.overwrite,
            )
        except (ConfigError, XCStudyError, ValueError) as e:
            print(f'XC concordance run failed: {e}', file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(manifest, indent=1, default=str))
        else:
            print(
                f"Completed XC matched-slope concordance ({len(manifest['evaluated'])} evaluated, "
                f"{len(manifest['skipped'])} skipped) -> {manifest['output']}"
            )
        return 0
    if args.command == 'sequencing':
        from .sequencing_studies import (
            SequencingStudyError,
            discover_sequencing_studies,
            load_sequencing_study_config,
            run_sequencing_study,
            validate_sequencing_study_config,
        )
        if args.seq_action == 'list':
            found = [p.stem for p in discover_sequencing_studies(paths=paths)]
            if args.json:
                print(json.dumps(found, indent=1))
            else:
                for sid in found:
                    print(sid)
            return 0
        if args.seq_action == 'validate':
            targets = [args.seq_study] if args.seq_study else [p.stem for p in discover_sequencing_studies(paths=paths)]
            all_errs: dict[str, list[str]] = {}
            for sid in targets:
                try:
                    cfg, _ = load_sequencing_study_config(sid, paths=paths)
                    errs = validate_sequencing_study_config(cfg, paths=paths)
                except (ConfigError, SequencingStudyError) as e:
                    errs = [str(e)]
                if errs:
                    all_errs[sid] = errs
            if args.json:
                print(json.dumps({'checked': targets, 'errors': all_errs}, indent=1))
            elif all_errs:
                for sid, es in all_errs.items():
                    print(f'{sid}: INVALID', file=sys.stderr)
                    for e in es:
                        print(f'  - {e}', file=sys.stderr)
            else:
                print(f'All {len(targets)} Sequencing Study Configs valid: {", ".join(targets)}')
            return 2 if all_errs else 0
        if not args.seq_study:
            print('sequencing run requires a study ID or YAML path', file=sys.stderr)
            return 2
        try:
            manifest = run_sequencing_study(args.seq_study, paths=paths, overwrite=args.overwrite)
        except (ConfigError, SequencingStudyError, ValueError) as e:
            print(f'Sequencing study run failed: {e}', file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(manifest, indent=1, default=str))
        else:
            print(f"Completed sequencing study {manifest['id']} ({manifest['kind']}) -> {manifest['output']}")
        return 0
    if args.command == 'figures':
        from .plotting.synthesis_figures import build_synthesis_figures
        try:
            prov = build_synthesis_figures(
                paths=paths,
                studies_dir=args.studies_dir,
                out_dir=args.out,
                overwrite=args.overwrite,
            )
        except (ConfigError, ValueError, FileNotFoundError, FileExistsError) as e:
            print(f'Synthesis figure generation failed: {e}', file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(prov, indent=1, default=str))
        else:
            print(f"Wrote {len(prov['figures'])} synthesis figures -> {prov['output_dir']}")
            for f in prov['figures']:
                print(f"  - {f['id']}: {f['png']}")
        return 0
    if args.command == 'study-figures':
        from .plotting.study_figures import build_all_study_figures
        try:
            summary = build_all_study_figures(
                paths=paths,
                study_ids=args.studies or None,
                kinds=args.kind or None,
                overwrite=args.overwrite,
            )
        except (ConfigError, ValueError, FileNotFoundError, FileExistsError) as e:
            print(f'Per-study figure generation failed: {e}', file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(summary, indent=1, default=str))
        else:
            print(f"Wrote {summary['n_figures']} Layer 1 per-study figures across {summary['n_studies']} studies")
            for b in summary['studies']:
                print(f"  - {b['study_id']} ({b['kind']}): {len(b['figures'])} figure(s) -> {b['output_dir']}")
        return 0
    if args.command == 'audit':
        from .audit import audit_dataset, render_audit_markdown, write_audit_outputs
        from .recipes import RecipeError
        from .references import ReferenceAssetError
        try:
            rep = audit_dataset(
                args.dataset,
                population=args.population,
                paths=paths,
                metadata_only=args.metadata_only,
                use_cache=False if args.no_cache else None,
            )
        except (ConfigError, RecipeError, ReferenceAssetError, ValueError) as e:
            print(f'Cannot audit {args.dataset}: {e}', file=sys.stderr)
            return 2
        written = None
        if args.out or not args.json:
            if args.out:
                out_dir = Path(args.out)
            elif args.population:
                out_dir = paths.resolve('results', f'audits/{rep["dataset"]}/{args.population}')
            else:
                out_dir = paths.resolve('results', f'audits/{rep["dataset"]}')
            try:
                written = write_audit_outputs(rep, out_dir, overwrite=args.overwrite)
            except FileExistsError as e:
                print(str(e), file=sys.stderr)
                return 2
        if args.json:
            print(json.dumps(rep, indent=1, default=str))
        else:
            print(render_audit_markdown(rep))
            if written:
                print(f'Wrote {written[0]} and {written[1]}')
        return rep['exit_code']
    if args.command == 'manifests':
        from .manifests import load_manifests, validate_manifest
        from .preflight import MANIFESTS_REL, _locate
        try:
            found = load_manifests(_locate(paths.repo_root, MANIFESTS_REL))
        except (ConfigError, ValueError) as e:
            print(f'Cannot load manifests: {e}', file=sys.stderr)
            return 2
        bad = 0
        for ds, m in sorted(found.items()):
            errs = validate_manifest(m)
            bad += bool(errs)
            print(f'{ds}: ' + ('valid' if not errs else 'INVALID'))
            for e in errs:
                print(f'  - {e}')
        return 1 if bad else 0
    from .preflight import list_studies, report_json, run_preflight
    if args.list or not args.study:
        try:
            for k, v in list_studies(paths).items():
                print(f'{k:22s} {v["status"]:12s} {"inputs curated" if v["curated_inputs"] else "not curated   "}  {v["title"]}')
        except ConfigError as e:
            print(f'Invalid study registry: {e}', file=sys.stderr)
            return 2
        return 0
    rep = run_preflight(args.study, paths=paths, checksums=args.checksums,
                        registry=Path(args.registry) if args.registry else None)
    print(report_json(rep) if args.json else rep.text())
    return rep.verdict[1]


def main(argv=None):
    p=argparse.ArgumentParser(prog='itoa'); sub=p.add_subparsers(dest='command',required=True)
    for name in ['validate-data','run']:
        q=sub.add_parser(name); q.add_argument('--config',required=True); q.add_argument('--seed',type=int)
        if name=='run': q.add_argument('--out',required=True); q.add_argument('--plots',action='store_true')
    for name in ['plot','validate-results']:
        q=sub.add_parser(name); q.add_argument('--results',required=True)
    q=sub.add_parser('simulate'); q.add_argument('--scenario',default='all'); q.add_argument('--seed',type=int,default=42)
    for name, help_ in [('paths', 'show the resolved path configuration'),
                        ('preflight', 'check software and inputs for a study (environment tier; no scientific checks)'),
                        ('manifests', 'validate the dataset manifests'),
                        ('references', 'list, verify, or fetch shared Reference Assets'),
                        ('onboard', 'inspect local dataset files and emit a Draft Dataset Recipe'),
                        ('audit', 'run a pre-analysis Data Audit on a dataset using its manifest, recipe, and Reference Assets'),
                        ('study', 'validate or run a declarative Study Config (schema itoa-study-config/1)'),
                        ('paired', 'list, validate, or run a Paired Cross-Lineage Study (C3b & I1; schema itoa-paired-study/1)'),
                        ('developmental', 'list, validate, or run a Developmental Remodeling Study (Claim V1; schema itoa-developmental-study/1)'),
                        ('xc', 'run cross-cohort matched-slope concordance (Claim XC) against MESA 55-80'),
                        ('sequencing', 'list, validate, or run a Wave 4 Sequencing / Single-Cell Study (R1, longitudinal WGBS, ERRBS, padlock seq)'),
                        ('synthesis', 'aggregate completed Study Config runs into a cross-study Replication Ledger'),
                        ('figures', 'generate reproducible cross-study synthesis figures from results/studies/'),
                        ('study-figures', 'generate standard Layer 1 per-dataset figures from saved study tables'),
                        ('registry', 'validate the study registry and its links to the dataset manifests'),
                        ('site', 'write the static dataset site: one page per dataset manifest, plus an index')]:
        q=sub.add_parser(name, help=help_)
        q.add_argument('--repo-root', help='checkout to check (default: discovered; or ITOA_REPO_ROOT)')
        q.add_argument('--config-file', help='local path configuration (default: <repo>/itoa.local.yaml or ITOA_CONFIG)')
        q.add_argument('--json', action='store_true')
        if name == 'references':
            q.add_argument('ref_action', choices=['list', 'check', 'fetch'], help='action on Reference Assets')
            q.add_argument('assets', nargs='*', help='optional Reference Asset IDs (default: all non-optional assets)')
            q.add_argument('--include-optional', action='store_true', help='include optional assets (such as hg38 entries)')
            q.add_argument('--checksums', choices=['none', 'small', 'all'], default='all',
                           help='verify recorded SHA-256 during check (default: all)')
        if name == 'onboard':
            q.add_argument('dataset', help='dataset manifest ID (e.g. GSE279509)')
            q.add_argument('--out', help='target recipe path (default: config/recipes/<dataset>.yaml)')
            q.add_argument('--force', action='store_true', help='overwrite an existing recipe file')
            q.add_argument('--dry-run', action='store_true', help='inspect and print summary without writing a file')
        if name == 'study':
            q.add_argument('study_action', choices=['validate', 'run'], help='validate or run a Study Config')
            q.add_argument('study', help='study config ID (under config/studies/) or YAML path')
            q.add_argument('--population', action='append', help='limit run to specific Population (repeatable)')
            q.add_argument('--model', action='append', help='limit run to specific Analysis Model (repeatable)')
            q.add_argument('--out', help='override output directory')
            q.add_argument('--overwrite', action='store_true', help='allow overwriting an existing study output directory')
            q.add_argument('--check', action='store_true', help='metadata-only design dry-run (no matrix loading or outputs)')
        if name == 'synthesis':
            q.add_argument('studies', nargs='*', help='optional completed study IDs (default: all under results/studies/)')
            q.add_argument('--studies-dir', help='directory holding completed study folders (default: <results_root>/studies)')
            q.add_argument('--out', help='output folder for REPLICATION_LEDGER.md/json/csv (default: studies-dir)')
            q.add_argument('--overwrite', action='store_true', help='allow overwriting existing Replication Ledger files')
        if name == 'paired':
            q.add_argument('paired_action', choices=['list', 'validate', 'run'], help='action on Paired Cross-Lineage Studies')
            q.add_argument('paired_study', nargs='?', help='paired study ID (under config/paired/) or YAML path')
            q.add_argument('--overwrite', action='store_true', help='allow overwriting existing paired study outputs')
        if name == 'developmental':
            q.add_argument('dev_action', choices=['list', 'validate', 'run'], help='action on Developmental Remodeling Studies (V1)')
            q.add_argument('dev_study', nargs='?', help='developmental study ID (under config/developmental/) or YAML path')
            q.add_argument('--overwrite', action='store_true', help='allow overwriting existing developmental study outputs')
        if name == 'xc':
            q.add_argument('--out', help='output folder (default: <results_root>/xc)')
            q.add_argument('--min-age', type=float, default=55.0, help='minimum donor age (default: 55.0)')
            q.add_argument('--min-donors', type=int, default=20, help='minimum 55+ donors required (default: 20)')
            q.add_argument('--min-age-span', type=float, default=12.0, help='minimum age span in years (default: 12.0)')
            q.add_argument('--seed', type=int, default=42, help='split-half random seed (default: 42)')
            q.add_argument('--overwrite', action='store_true', help='overwrite existing XC outputs')
        if name == 'sequencing':
            q.add_argument('seq_action', choices=['list', 'validate', 'run'], help='action on Wave 4 Sequencing Studies')
            q.add_argument('seq_study', nargs='?', help='sequencing study ID (under config/sequencing/) or YAML path')
            q.add_argument('--overwrite', action='store_true', help='allow overwriting existing sequencing study outputs')
        if name == 'figures':
            q.add_argument('--studies-dir', help='directory holding completed study folders (default: <results_root>/studies)')
            q.add_argument('--out', help='output folder for synthesis figures (default: <studies-dir>/figures)')
            q.add_argument('--overwrite', action='store_true', help='allow overwriting existing synthesis figures')
        if name == 'study-figures':
            q.add_argument('studies', nargs='*', help='optional study IDs (default: all completed Layer 1 studies)')
            q.add_argument('--kind', action='append', choices=['adult', 'paired', 'developmental', 'sequencing'],
                           help='limit to specific study kind(s) (repeatable)')
            q.add_argument('--overwrite', action='store_true', help='allow overwriting existing per-study figures')
        if name == 'audit':
            q.add_argument('dataset', help='dataset ID or path to a Dataset Recipe YAML')
            q.add_argument('--population', help='audit a single named Population (default: all populations in recipe)')
            q.add_argument('--out', help='output folder for audit.json and AUDIT.md (default: <results_root>/audits/<dataset>/)')
            q.add_argument('--overwrite', action='store_true', help='allow overwriting existing audit.json / AUDIT.md')
            q.add_argument('--metadata-only', action='store_true', help='skip full matrix scan (marks audit PARTIAL)')
            q.add_argument('--no-cache', action='store_true', help='force streaming raw matrix even when a beta_cache is declared')
        if name == 'preflight':
            q.add_argument('study', nargs='?'); q.add_argument('--list', action='store_true')
            q.add_argument('--checksums', choices=['none','small','all'], default='small',
                           help='verify recorded SHA-256: none, files up to 64 MB (default), or all')
            q.add_argument('--registry', help='study registry (default: analyses/studies.yaml)')
        if name == 'site':
            q.add_argument('--out', help='output folder (default: <repo>/site); replaced on every build')
            q.add_argument('--figures-root', action='append', metavar='CHECKOUT',
                           help='another checkout to search for registered figures after this one (repeatable)')
            q.add_argument('--copy-figures', action='store_true',
                           help='copy figure files into the site instead of linking to them where they are')
    args=p.parse_args(argv)
    if args.command in ['paths','preflight','manifests','references','onboard','audit','study','paired','developmental','xc','sequencing','synthesis','figures','study-figures','registry','site']:
        import sys
        sys.exit(_environment_commands(args))
    if args.command in ['validate-data','run']:
        d=Dataset.from_config(args.config); c=d.provenance['config']
        if args.command=='validate-data': print(json.dumps(d.provenance.get('quality_control',{'shape':d.beta.shape}))); return
        settings=dict(c.get('reference',{}))
        if args.seed is not None: settings['seed']=args.seed
        r=Reference.fit(d,**settings); result=Analysis(d,r).run(**c.get('analysis',{})); result.regression(); result.export(args.out)
        if args.plots:
            from .plotting import Plotter
            Plotter(result).export_all()
        print(json.dumps(result.manifest['validation']))
    elif args.command=='simulate':
        from .simulation.scenarios import validate_scenarios
        print(json.dumps(validate_scenarios(args.seed,args.scenario),indent=2))
    else:
        r=Results.load(args.results)
        if args.command=='validate-results': print(json.dumps(r.validate()))
        else:
            from .plotting import Plotter
            Plotter(r).export_all()


if __name__=='__main__': main()
