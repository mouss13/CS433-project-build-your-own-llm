"""
Selection filters of our data config (project description, Section 5.3.1): keep(document, record) -> bool.
They only choose documents of the catalog; they never change the text. None of them uses a model.
"""
import re


def _user_text(document):
    content = document["messages"][0]["content"]
    if isinstance(content, list):
        content = " ".join(part.get("text", "") for part in content)
    return content


def metamath_forward(document, record):
    """MetaMathQA without its backward questions (types GSM_SV and GSM_FOBAR, a third of the rows): they all ask for
    "the value of unknown variable x", and half of their answers start "To solve this problem, we need to determine
    the value of x, which represents ...". A model trained on them answers short questions such as "What is 62 minus 3?"
    with that template and an invented story (150 of the 200 arithmetic answers of the first SFT pass)."""
    return "unknown variable" not in _user_text(document)


# ---- short solutions (round 9 of experiments/PLAN.md)
# The evaluation holds the easy part of each task: bare arithmetic (one calculation), GSM8K problems of at most two
# steps, word problems with two numbers (one operation). Most solutions of the catalog are longer, and a model trained
# on them keeps going after the step that answers the question. These filters keep the solutions of the same length
# as the evaluation asks for.

def _answer_parts(document):
    """The parts of the answer: text, calculator calls (type `python`) and their results (`python_output`)."""
    content = document["messages"][-1]["content"]
    return content if isinstance(content, list) else [{"type": "text", "text": content}]


def _calculator_calls(document):
    return sum(part.get("type") == "python" for part in _answer_parts(document))


def gsm8k_short(document, record):
    """GSM8K problems whose solution has one or two calculator calls (36% of the rows; 64% have three or more).
    The subset gsm8k_easy holds the problems of at most two steps, and a bare arithmetic question needs one."""
    return 1 <= _calculator_calls(document) <= 2


def gsm8k_one_step(document, record):
    """GSM8K problems whose solution has exactly one calculator call (5% of the rows)."""
    return _calculator_calls(document) == 1


_CODE_BLOCK = re.compile(r"```(?:python)?\n(.*?)```", re.S)
_DOCSTRING = re.compile(r'""".*?"""|\'\'\'.*?\'\'\'', re.S)
_STRING = re.compile(r'"[^"\n]*"|\'[^\'\n]*\'')
_TOKEN = re.compile(r"\d[\d_]*\.?\d*(?:[eE][-+]?\d+)?|\.\d+|[A-Za-z_]\w*|\*\*=?|//=?|[-+*/%]=?|\S")
_OPERATORS = {"+", "-", "*", "/", "//", "%", "**", "+=", "-=", "*=", "/=", "//=", "%=", "**="}
# after one of these (or at the start of a line, or after an operator), a + or a - is a sign, not an operation
_OPENERS = {"(", "[", "{", ",", "=", ":", "<", ">", "!", "return", "and", "or", "not", "in", "if", "else", "print"}


def count_operations(code):
    """Number of arithmetic operators (+ - * / // % ** and their assignment forms) in the body of a program.
    A plain scan of the text, so that the count is the same with every Python version: docstrings, comments, string
    literals and the `def` and `import` lines are skipped."""
    count = 0
    for line in _DOCSTRING.sub(" ", code).splitlines():
        line = _STRING.sub(" ", line.split("#", 1)[0]).strip()
        if not line or line.startswith(("def ", "import ", "from ")):
            continue
        previous = None
        for token in _TOKEN.findall(line):
            if token in _OPERATORS:
                sign = token in ("+", "-") and (previous is None or previous in _OPERATORS or previous in _OPENERS)
                count += not sign
            previous = token
    return count


def tinygsm_one_step(document, record):
    """TinyGSM problems whose program has exactly one arithmetic operation (18% of the rows). 192 of the 200
    python_math problems of the validation suite have two numbers, so their program needs one operation; the programs
    of TinyGSM have three or more in 56% of the rows."""
    text = "".join(part.get("text", "") for part in _answer_parts(document))
    block = _CODE_BLOCK.search(text)
    return count_operations(block.group(1) if block else text) == 1
