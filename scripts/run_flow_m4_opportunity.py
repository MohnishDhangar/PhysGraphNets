"""Run the predeclared, separately budgeted level-16 CPU opportunity campaign."""
from argparse import ArgumentParser
from pathlib import Path

from physgraph.experiments.flow_m4_opportunity import prepare_graph_continuation, recheck_graph, run


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait-s", type=int, default=75, choices=range(0,181), metavar="0–180")
    parser.add_argument("--unspent",type=Path)
    parser.add_argument("--recheck-graph",action="store_true")
    parser.add_argument("--analyze",action="store_true")
    parser.add_argument("--continue-from",type=Path)
    parser.add_argument("--evidence",type=Path)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    if arguments.continue_from or arguments.evidence:
        if (not arguments.continue_from or not arguments.evidence or not arguments.recheck_graph
                or arguments.analyze or arguments.unspent):
            parser.error("continuation needs --recheck-graph, --continue-from and --evidence")
        prepare_graph_continuation(arguments.continue_from.resolve(),output,arguments.evidence.resolve())
    if arguments.analyze:
        from physgraph.experiments.flow_m4_opportunity_analysis import analyze

        print(analyze(output)["projection"]["decision"])
        return 0
    if arguments.recheck_graph:
        result = recheck_graph(output,wait_s=arguments.wait_s)
    else:
        result = run(output,wait_s=arguments.wait_s,
                     unspent=arguments.unspent.resolve() if arguments.unspent else None)
    print(f"{result['status']}. Charged {result['charged_s']:.3f} s")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
