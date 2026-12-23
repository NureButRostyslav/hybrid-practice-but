"""HYBRID (neuro-symbolic) pipeline:

    problem text --(LLM formalizer)--> IR --(validation)--> Z3 solver --(presentation)--> answer

This is the main thing your team builds. The plumbing is here; the parts marked TODO(team) are yours.
Suggested order of work:
    1. write FORMALIZER_PROMPT and get formalize() returning sensible IR for one simple problem;
    2. implement validate_ir();
    3. add ONE retry with feedback in solve();
    4. fix run_solver() so that "unique" and "multiple" can be told apart;
    5. (extension) replace the LLM-based present() with deterministic code for some problem types.

See docs/ir.md for the IR format.
"""
import json
import re
from typing import Any, Optional, Union

from pydantic import BaseModel, Field

import ir_solver
import llm
from answer import Answer


class HybridError(Exception):
    """The hybrid pipeline could not produce an answer (recorded by run.py as an error, not as status "none")."""


class ValuesDomain(BaseModel):
    values: list[int]


class IRModel(BaseModel):
    """JSON schema the formalizer must follow. Keep it in sync with docs/ir.md."""
    variables: dict[str, Union[list[int], ValuesDomain]]
    all_different: list[list[str]] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list, max_length=40)
    objective: Optional[dict[str, str]] = None


# Compact IR description for the model. You may edit it, but keep it consistent with ir_solver.py.
IR_SPEC = """IR format (JSON):
{
  "variables": {"<name>": [lo, hi]  or  {"values": [v1, v2, ...]}},     integer variables and their domains
  "all_different": [["<name>", ...], ...],                                 groups whose values must all differ
  "constraints": ["<expression>", ...],                                    every expression must be true
  "objective": {"maximize": "<expression>"}  or  {"minimize": "<expression>"}   ONLY for optimisation problems
}
Expressions may use: integer numbers, variable names, + - * // %, == != < <= > >=, and, or, not, abs(), parentheses.
Inside arithmetic a comparison counts as 1 (true) or 0 (false), e.g. "(A == 1) + (B == 1) == 1".
Variable names must be identifiers: letters, digits and underscores only, no spaces."""

SYSTEM = "You translate logic puzzles into a formal constraint representation. You answer only with JSON."

# TODO(team): this prompt is the heart of the hybrid pipeline. Things worth considering:
#   * how should the model choose variables? (one variable per entity? per attribute value?)
#   * how should it encode positions, days, "morning/afternoon", "next to", "between", "at most"?
#   * facts that the text does not state but that the model must know (calendar, working week, ...);
#   * a worked example (few-shot) on a puzzle that is NOT in your set;
#   * how to encode knights and knaves: a statement S by person X becomes  X == (S).
FORMALIZER_PROMPT = """Translate the puzzle below into the IR format. Do not solve the puzzle.

{ir_spec}

Rules for variables:
1. Create one integer variable for each object, person and attribute value (name, city, item, task, ...). Its value is the position, day or amount assigned to it.
2. Number ordered positions and days from 1: first = 1, second = 2; Monday = 1, Tuesday = 2, Wednesday = 3, Thursday = 4, Friday = 5. Days and positions are numbers, never variables.
3. If the values form a range, use [lo, hi]. If the puzzle lists the exact allowed values, such as 2, 5 and 9, use {{"values": [2, 5, 9]}} for every variable.
4. If values must differ, put the variables into an all_different group. Make a separate group for each category: names in one group, items in another. Never mix categories in one group.

Rules for constraints:
5. Write every numbered condition exactly once. Do not skip, repeat or invent conditions.
6. Each constraint is one expression with declared variable names and integers. Never use lists, quotes or words inside an expression.

How to translate phrases:
- "X is in position 3"  ->  X == 3
- "X is not in position 3"  ->  X != 3
- "the person X has Y", "the person with X has Y"  ->  X == Y
- "X is immediately before / directly in front of / immediately left of Y"  ->  X + 1 == Y
- "X is somewhere before / left of Y"  ->  X < Y
- "X is somewhere after / behind Y"  ->  X > Y
- "X is next to Y", "consecutive"  ->  abs(X - Y) == 1
- "X is older / heavier / more than Y"  ->  X > Y
- "X is twice as much as Y"  ->  X == 2 * Y
- "X is as much as Y and Z together"  ->  X == Y + Z
- "X is the largest / heaviest of X, Y, Z"  ->  X > Y and X > Z   (compare with the others, do not guess a number)
- "X is not the largest", allowed values 2, 5, 9  ->  X != 9

Example puzzle:
Three friends, Max, Lina and Igor, live on floors 1 to 3, one per floor. Each has a different pet: a cat, a dog or a parrot.
1. Max has the dog.
2. The person with the cat lives immediately below the person with the parrot.
3. Lina does not live on floor 1.
4. The person with the cat lives on floor 1.

Example IR:
{{"variables": {{"Max": [1, 3], "Lina": [1, 3], "Igor": [1, 3], "cat": [1, 3], "dog": [1, 3], "parrot": [1, 3]}},
 "all_different": [["Max", "Lina", "Igor"], ["cat", "dog", "parrot"]],
 "constraints": ["Max == dog", "cat + 1 == parrot", "Lina != 1", "cat == 1"]}}

Now translate this puzzle.

Puzzle:
{text}
{feedback}"""


def formalize(problem: dict, feedback: Optional[str] = None) -> dict:
    """Ask the model for an IR encoding of the problem. `feedback` = error messages from a previous attempt."""
    fb = f"\nYour previous encoding was rejected:\n{feedback}\nFix these problems.\n" if feedback else ""
    prompt = FORMALIZER_PROMPT.format(ir_spec=IR_SPEC, text=problem["text"], feedback=fb)
    parsed, raw = llm.ask_json(prompt, IRModel, system=SYSTEM)
    ir = parsed.model_dump(exclude_none=True)
    for name, dom in ir["variables"].items():
        if isinstance(dom, list) and len(dom) > 2:
            ir["variables"][name] = {"values": dom}
    return ir


def validate_ir(ir: dict) -> list:
    """Return a list of human-readable error messages; an empty list means the IR is valid.

    TODO(team). Things to check:
      * every domain is [lo, hi] with lo <= hi, or {"values": [...]} with integers;
      * every name used in all_different / constraints / objective is a declared variable;
      * every constraint parses and uses only allowed syntax.
    Hint: ir_solver.build(ir) raises ValueError with a readable message for unknown variables and
    unsupported syntax - you can call it inside try/except and turn the exception into an error message.
    """
    errors = []
    variables = ir.get("variables", {})
    if not variables:
        return ["no variables declared"]

    # 1. Domains
    for name, dom in variables.items():
        if not name.isidentifier():
            errors.append(f"bad variable name '{name}': use letters, digits and underscores, no spaces")
        values = dom.get("values") if isinstance(dom, dict) else dom
        if not isinstance(values, list) or not values or not all(isinstance(v, int) for v in values):
            errors.append(f"domain of '{name}' must contain only integers")
        elif isinstance(dom, list) and len(dom) != 2:
            errors.append(f"domain of '{name}' is {dom}: a range needs exactly two numbers [lo, hi]; "
                          f'for listed values write {{"values": {dom}}}')
        elif isinstance(dom, list) and dom[0] > dom[1]:
            errors.append(f"domain of '{name}' is {dom}: lo is greater than hi")

    # 2. Names in all_different
    for group in ir.get("all_different", []):
        for name in group:
            if name not in variables:
                errors.append(f"unknown variable in all_different: {name}")

    # 3. Expressions: check them one by one, with dummy domains
    expressions = list(ir.get("constraints", []))
    expressions += list((ir.get("objective") or {}).values())
    dummy = {name: [0, 1] for name in variables}
    for expr in expressions:
        try:
            ir_solver.build({"variables": dummy, "constraints": [expr]})
        except (ValueError, SyntaxError) as e:
            errors.append(f"bad expression '{expr}': {e}")

    return errors


def run_solver(ir: dict) -> dict:
    """Run Z3 on the IR. Returns {"status": ..., "solutions": [...], "objective": ...}.

    TODO(team): with limit=1 the solver stops after the first solution, so it reports "unique" even when
    several solutions exist. Think about what limit you need to tell "unique" from "multiple".
    """
    return ir_solver.solve(ir, limit=2)


PRESENT_PROMPT = """A puzzle has been solved by a constraint solver. Rewrite the solver's result in the required
answer format. Do NOT solve the puzzle again - only translate the solver's assignment.

Puzzle:
{text}

Encoding used by the solver:
{ir}

Solver assignment (variable -> value):
{assignment}

{answer_format}"""

def present_directly(problem: dict, assignment: dict) -> Optional[dict]:
    """Build the solution without the model when the format is "name -> integer". Return None if it is not."""
    match = re.search(r'maps each of (.+?) to [^"]*\(integer', problem["answer_format"])
    if not match:
        return None
    solution = {}
    for name in re.findall(r'"([^"]+)"', match.group(1)):
        variable = name.replace(" ", "_")
        if variable not in assignment:
            return None
        solution[name] = assignment[variable]
    return solution

def present(problem: dict, ir: dict, result: dict) -> dict:
    """Turn the solver result into the required answer format.

    Provided baseline: the model translates the assignment. This is a weak point - the model can
    introduce errors AFTER the solver. Status and objective are always taken from the solver, never
    from the model. Extension: write deterministic code for problem types where the mapping is obvious.
    """
    status = result["status"]
    if status == "none":
        return Answer(status="none").model_dump()
    solution = present_directly(problem, result["solutions"][0])
    if solution is not None:
        return Answer(status=status, solution=solution, objective=result.get("objective")).model_dump()
    prompt = PRESENT_PROMPT.format(text=problem["text"], ir=json.dumps(ir, ensure_ascii=False),
                                   assignment=json.dumps(result["solutions"][0], ensure_ascii=False),
                                   answer_format=problem["answer_format"])
    parsed, raw = llm.ask_json(prompt, Answer)
    return Answer(status=status, solution=parsed.solution, objective=result.get("objective")).model_dump()


def solve(problem: dict) -> dict:
    """Returns {"answer": <Answer as dict>, "trace": {...}}. Raise HybridError if no answer can be produced."""
    trace = {"attempts": []}

    ir = formalize(problem)
    errors = validate_ir(ir)
    trace["attempts"].append({"ir": ir, "errors": errors})

    # TODO(team): if `errors` is not empty, make ONE more attempt:
    #   ir = formalize(problem, feedback="\n".join(errors)); errors = validate_ir(ir); record it in trace.
    if errors:
        feedback = "\n".join(errors) + "\nYour previous encoding was:\n" + json.dumps(ir, ensure_ascii=False)
        ir = formalize(problem, feedback=feedback)
        errors = validate_ir(ir)
        trace["attempts"].append({"ir": ir, "errors": errors})
    if errors:
        raise HybridError("invalid IR after retry: " + "; ".join(errors)
                          + " | attempts: " + json.dumps(trace["attempts"], ensure_ascii=False))

    try:
        result = run_solver(ir)
    except ValueError as e:                      # the solver rejected the IR
        raise HybridError(f"solver rejected the IR: {e}") from e
    trace["solver"] = {"status": result["status"], "n_solutions": len(result["solutions"]),
                       "objective": result.get("objective"),
                       "first_solution": result["solutions"][0] if result["solutions"] else None}

    answer = present(problem, ir, result)
    return {"answer": answer, "trace": trace}
