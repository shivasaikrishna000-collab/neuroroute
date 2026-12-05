from __future__ import annotations

import ast
import math
import operator
import re
import statistics
import time
from typing import Any

# Safe AST math & data computation sandbox
_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "pow": pow,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "ceil": math.ceil,
    "floor": math.floor,
    "mean": statistics.mean,
    "median": statistics.median,
    "stdev": statistics.stdev,
    "pstdev": statistics.pstdev,
    "variance": statistics.variance,
}

_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _eval_ast(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
        return _SAFE_CONSTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPERATORS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and isinstance(right, (int, float)) and abs(right) > 1000:
            raise ValueError("Exponent exceeds safe limit")
        return _SAFE_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPERATORS:
        return _SAFE_OPERATORS[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.List):
        return [_eval_ast(elt) for elt in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_ast(elt) for elt in node.elts)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_FUNCS.get(node.func.id)
        if fn is None:
            raise ValueError(f"Disallowed function: {node.func.id}")
        args = [_eval_ast(a) for a in node.args]
        return fn(*args)
    raise ValueError(f"Unsupported expression construct: {type(node).__name__}")


def safe_eval_math(expr: str) -> Any:
    cleaned = expr.replace("^", "**").strip()
    tree = ast.parse(cleaned, mode="eval")
    return _eval_ast(tree)


class ToolSandbox:
    """Executes deterministic calculations, financial/statistical formulas, and quadratic solvers."""

    def execute_for_query(self, query: str) -> tuple[list[dict[str, Any]], float, bool]:
        t0 = time.perf_counter()
        outputs: list[dict[str, Any]] = []
        q_lower = query.lower()

        # 1. Compound interest detector: e.g. "compound interest on 25000 at 7.5 percent over 12 years"
        ci_match = re.search(
            r"(?:compound\s+interest|invest\w*|principal).*?(\d[\d,]*(?:\.\d+)?).*?(\d+(?:\.\d+)?)\s*(?:%|percent).*?(\d+(?:\.\d+)?)\s*year",
            q_lower,
        )
        if ci_match:
            p = float(ci_match.group(1).replace(",", ""))
            r = float(ci_match.group(2)) / 100.0
            t = float(ci_match.group(3))
            annual_amount = p * ((1.0 + r) ** t)
            monthly_amount = p * ((1.0 + r / 12.0) ** (12.0 * t))
            outputs.append(
                {
                    "tool": "financial_compound_interest",
                    "verified": True,
                    "inputs": {"principal": p, "rate": r, "years": t},
                    "result": {
                        "annual_compounding_total": round(annual_amount, 2),
                        "annual_interest_earned": round(annual_amount - p, 2),
                        "monthly_compounding_total": round(monthly_amount, 2),
                    },
                }
            )

        # 2. Quadratic equation solver: ax^2 + bx + c = 0
        quad_match = re.search(
            r"([+-]?\s*\d*\.?\d*)\s*x\s*(?:\^2|\*\*2)\s*([+-]\s*\d*\.?\d*)\s*x\s*([+-]\s*\d+\.?\d*)\s*=\s*0",
            query.replace(" ", ""),
            re.IGNORECASE,
        )
        if quad_match:
            a_str, b_str, c_str = quad_match.groups()
            a = float(a_str if a_str not in {"", "+", "-"} else (a_str + "1"))
            b = float(b_str if b_str not in {"", "+", "-"} else (b_str + "1"))
            c = float(c_str)
            disc = b * b - 4 * a * c
            if disc >= 0:
                r1 = (-b + math.sqrt(disc)) / (2 * a)
                r2 = (-b - math.sqrt(disc)) / (2 * a)
                roots = [round(r1, 6), round(r2, 6)]
            else:
                real = round(-b / (2 * a), 6)
                imag = round(math.sqrt(-disc) / (2 * a), 6)
                roots = [f"{real}+{imag}i", f"{real}-{imag}i"]
            outputs.append(
                {
                    "tool": "algebra_quadratic_solver",
                    "verified": True,
                    "inputs": {"a": a, "b": b, "c": c, "discriminant": disc},
                    "result": {"roots": roots},
                }
            )

        # 3. Statistical list calculations (mean / median / stdev / variance)
        if any(k in q_lower for k in ("mean", "average", "median", "standard deviation", "stdev", "variance")):
            nums = [float(x) for x in re.findall(r"(?<![a-zA-Z_])-?\d+(?:\.\d+)?", query)]
            if len(nums) >= 3:
                outputs.append(
                    {
                        "tool": "python_statistics",
                        "verified": True,
                        "inputs": {"values": nums},
                        "result": {
                            "count": len(nums),
                            "sum": round(sum(nums), 6),
                            "mean": round(statistics.mean(nums), 6),
                            "median": round(statistics.median(nums), 6),
                            "sample_stdev": round(statistics.stdev(nums), 6),
                            "population_stdev": round(statistics.pstdev(nums), 6),
                        },
                    }
                )

        # 4. Direct arithmetic / math expression evaluation
        if not outputs:
            expr_candidates = re.findall(
                r"(?:[a-zA-Z_]+\([^)]+\)|[\d\.\(\)\s]+(?:[\+\-\*/\^%][\d\.\(\)\sa-zA-Z_]+)+)",
                query,
            )
            for cand in expr_candidates:
                cand_s = cand.strip()
                if len(cand_s) < 3:
                    continue
                try:
                    val = safe_eval_math(cand_s)
                    if isinstance(val, (int, float)):
                        outputs.append(
                            {
                                "tool": "python_ast_calculator",
                                "verified": True,
                                "expression": cand_s,
                                "result": round(val, 6) if isinstance(val, float) else val,
                            }
                        )
                        break
                except Exception:
                    continue

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        verified = any(o.get("verified") for o in outputs)
        return outputs, round(elapsed_ms, 2), verified
