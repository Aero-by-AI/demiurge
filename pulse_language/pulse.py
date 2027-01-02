"""Pulse, from the command line.

    pulse.py assemble TRACE.jsonl [--rank direct|path] [--take 8] [--strength 0] [--draws 5]   trace -> program
    pulse.py assemble CASE.json                                                                 case of live-weights -> program
    pulse.py compile PROGRAM.pulse [--model MODEL.gguf] [--directions FOLDER]                   program -> .circuit file
--directions: where the measured regions (.npz) and the cases of live-weights (.npy) are, if the program has a Concept.
--model: whose words they are, if the program has questions, Between, Keep or a stop. The first file is enough; no weight is read.
Both write to the screen, or to the file of -o."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'compiler'))
import from_case  # noqa: E402
import from_trace  # noqa: E402
import pulse_front  # noqa: E402
import signals  # noqa: E402, F401  puts When, At(FirstWord), Along, Push, Skip and the stops in pulse_front
import memory  # noqa: E402, F401  puts Memory, At(WakeUp) and Fire
from directions import Directions  # noqa: E402
from words import Words  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('what', choices=('assemble', 'compile'))
    parser.add_argument('file')
    parser.add_argument('-o', '--out')
    parser.add_argument('--rank', choices=tuple(from_trace.CREDITS), default='direct')
    parser.add_argument('--take', type=int, default=8)
    parser.add_argument('--strength', type=float, default=0.0)
    parser.add_argument('--draws', type=int, default=5)
    parser.add_argument('--model')
    parser.add_argument('--directions')
    a = parser.parse_args()
    path = Path(a.file)
    try:
        if a.what == 'assemble':
            text = from_case.assemble(path) if path.suffix == '.json' else from_trace.assemble(from_trace.read_trace(path), path.stem, a.rank, a.take, a.strength, a.draws)
        else:
            words = Words(a.model) if a.model else None
            if a.directions and not words:
                sys.exit(f'{path.name}: --directions needs --model, to see that they were measured in it')
            directions = Directions(a.directions, words.layers, words.hidden) if a.directions else None
            context = dict(layers=words.layers, regions=directions.names if directions else None) if words else None
            plan = pulse_front.compile_program(path.read_text(encoding='utf-8'), context)
            if 'circuits' not in plan:
                sys.exit(f'{path.name}: no Circuit in this program; the weight part runs in the panel')
            if pulse_front.needs_words(plan) and not a.model:
                sys.exit(f'{path.name}: this program has questions or words, say of which model with --model')
            if pulse_front.needs_directions(plan) and not directions:
                sys.exit(f'{path.name}: this program has a Concept, say where the directions are with --directions')
            text = pulse_front.write_circuits(plan, words, directions)
            for line, said in plan.get('warnings', ()):
                print(f'{path.name}: warning, line {line}: {said}', file=sys.stderr)
    except (pulse_front.SourceError, from_trace.TraceError, OSError, ValueError) as e:
        sys.exit(f'{path.name}: {e}')
    if a.out:
        Path(a.out).write_text(text, encoding='utf-8', newline='\n')
    else:
        sys.stdout.write(text)


if __name__ == '__main__':
    main()
