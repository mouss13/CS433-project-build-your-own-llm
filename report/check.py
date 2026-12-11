"""
Check report.tex without a LaTeX engine: every command it uses is defined, every citation is in references.bib,
every \\ref has its \\label, every file it reads exists, and braces and environments are balanced. It also counts the
words of the main text. Run from the repository root:

    python report/check.py

This does not replace compiling: it cannot see overfull lines or the page count.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
read = lambda name: open(os.path.join(HERE, name), encoding="utf-8").read()
strip_comments = lambda text: re.sub(r"(?<!\\)%.*", "", text)

# Commands of LaTeX, IEEEtran and the packages loaded in the preamble that the report uses.
KNOWN = set("""documentclass usepackage input newcommand textcolor texttt begin end title author IEEEauthorblockN
IEEEauthorblockA maketitle section label ref cite textbf emph item centering caption small includegraphics columnwidth
bibliographystyle bibliography clearpage onecolumn appendices times pm text toprule midrule bottomrule endhead quad
ensuremath dagger cdot leq pending pymath hypersetup textwidth""".split())


def main():
    tex = strip_comments(read("report.tex"))
    numbers = strip_comments(read("generated/numbers.tex"))
    problems = []

    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", numbers + tex))
    inputs = re.findall(r"\\input\{([^}]+)\}", tex)
    full = tex
    for name in inputs:
        path = name if name.endswith(".tex") else name + ".tex"
        if not os.path.exists(os.path.join(HERE, path)):
            problems.append(f"missing input file: {path}")
        else:
            full += "\n" + strip_comments(read(path))
    used = set(re.findall(r"\\([A-Za-z]+)", full.replace("\\\\", " ")))      # a line break (\\) is not a command name
    for name in sorted(used - defined - KNOWN):
        problems.append(f"command not defined: \\{name}")
    in_text = set(re.findall(r"\\([A-Za-z]+)", tex))
    unused = sorted(n for n in set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", numbers)) if n not in in_text)

    bib = set(re.findall(r"@\w+\{([^,]+),", read("references.bib")))
    cited = {k.strip() for group in re.findall(r"\\cite\{([^}]+)\}", tex) for k in group.split(",")}
    problems += [f"citation not in references.bib: {k}" for k in sorted(cited - bib)]
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    problems += [f"reference without label: {k}" for k in sorted(set(re.findall(r"\\ref\{([^}]+)\}", tex)) - labels)]
    for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex):
        if not os.path.exists(os.path.join(HERE, name + ".pdf")):
            problems.append(f"missing figure: {name}.pdf")

    for label, text in (("report.tex", tex), ("the generated files", full[len(tex):])):
        plain = text.replace("\\{", "").replace("\\}", "")
        if plain.count("{") != plain.count("}"):
            problems.append(f"unbalanced braces in {label}: {plain.count('{')} opening, {plain.count('}')} closing")
        dollars = len(re.findall(r"(?<!\\)\$", text))
        if dollars % 2:
            problems.append(f"odd number of $ in {label}: {dollars}")
    stack = []
    for kind, env in re.findall(r"\\(begin|end)\{([^}]+)\}", full):
        if kind == "begin":
            stack.append(env)
        elif not stack or stack.pop() != env:
            problems.append(f"\\end{{{env}}} does not match the open environment")
    problems += [f"environment not closed: {env}" for env in stack]
    names = r"\\(?:label|ref|input|includegraphics|cite|bibliography|bibliographystyle|usepackage|documentclass)(?:\[[^\]]*\])?\{[^}]*\}"
    for line in full.splitlines():
        if line.lstrip().startswith("\\newcommand"):
            continue                                                         # #1 is an argument there
        if re.search(r"(?<!\\)[#_]", re.sub(r"\$[^$]*\$|" + names, "", line)):
            problems.append(f"unescaped # or _ outside math: {line.strip()[:90]}")

    main_text = tex.split("\\maketitle", 1)[1].split("\\bibliographystyle", 1)[0]
    main_text = re.sub(r"\\begin\{(table\*?|figure)\}.*?\\end\{\1\}", " ", main_text, flags=re.S)
    main_text = re.sub(r"\\(cite|ref|label|input)\{[^}]*\}", " ", main_text)
    generated = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", numbers))
    in_main = re.findall(r"\\([A-Za-z]+)", main_text)
    quoted = sum(name in generated for name in in_main)                      # a generated number prints as a word or a few
    main_text = re.sub(r"\\[A-Za-z]+\*?|[{}$~]", " ", main_text)
    words = len(re.findall(r"[A-Za-z0-9][A-Za-z0-9.,%'-]*", main_text))
    # places that wait for a result: written in the text, or generated numbers that the text uses
    waiting = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{\\pending\{", numbers))
    pending = len(re.findall(r"\\pending\{", tex.replace("\\newcommand{\\pending}", ""))) \
        + sum(len(re.findall(r"\\" + name + r"(?![A-Za-z])", tex)) for name in waiting)

    print(f"commands used: {len(used)} | generated numbers: {len(defined)} (not used in the text: {len(unused)})")
    print(f"citations: {len(cited)} of {len(bib)} entries | labels: {len(labels)} | inputs: {len(inputs)}")
    print(f"main text: about {words} words and {quoted} generated numbers | places that wait for a result: {pending}")
    for p in problems:
        print("PROBLEM:", p)
    print("no problem found" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
